import os
import sys
import json
import argparse
import numpy as np
import time
from tqdm import tqdm
from typing import List, Dict
import torch
import warnings
import traceback
import signal
from PIL import Image
from vlmcache.cli import add_vlmcache_args, normalize_vlmcache_args
from vlmcache.runtime import build_qwen_chat_kwargs, finalize_qwen_chat_run

# 导入 Qwen2/Qwen2.5-VL 通用推理模块
try:
    from qwen2_vl.model import Qwen2VLChat
    from qwen_vl_utils import smart_resize
except ImportError as e:
    print(f"Error importing Qwen2/Qwen2.5-VL inference modules: {e}")
    print("请确保 'qwen2_vl.model' 和 'qwen_vl_utils' 在您的PYTHONPATH中。")
    sys.exit(1)

# 导入评估脚本，假设它与此文件在同一目录下
try:
    from evaluate_android_control import evaluate_android_control_action, evaluate_type_only
except ImportError as e:
    print(f"Error importing evaluation module: {e}")
    sys.exit(1)

# 辅助函数，用于多进程加载图像
def _process_image_worker(args):
    try:
        image_root, image_path, resized_width, resized_height = args
        image = Image.open(os.path.join(image_root, image_path))
        if image.size != (resized_width, resized_height):
            image = image.resize((resized_width, resized_height))
        return image
    except Exception as e:
        print(f"Error processing image {args[1] if len(args) > 1 else 'unknown'}: {e}")
        return None

def init_worker():
    """多进程工作进程初始化函数，忽略SIGINT信号以避免中断整个程序。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)

def set_seed(seed: int):
    """设置随机种子以确保可复现性。"""
    print(f"Setting random seed to {seed}...")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def qwen_dump_image_wrapper(line_dict_from_model):
    """适配 Qwen2VLChat 的 dump_image 方法，直接返回图片路径。"""
    return line_dict_from_model['image']

def generate_jobs_from_filtered_data(image_root: str, eval_file: str, eval_type: str, thinking: bool, max_pixels: int, use_simplified_prompt: bool = False) -> List[Dict]:
    """
    根据过滤后的数据集目录结构生成任务列表。
    """
    with open(eval_file, 'r', encoding='utf-8') as f:
        original_data = json.load(f)

    # 将原始数据转换为字典，方便根据 episode_id 和 step 快速查找
    original_data_map = {}
    for entry in original_data:
        episode_id = str(entry['episode']['episode_id'])
        original_data_map[episode_id] = entry

    jobs = []
    
    for subdir_name in tqdm(os.listdir(image_root), desc='Generating jobs from filtered data'):
        # 解析子目录名称以获取 episode_id
        parts = subdir_name.split('_')
        if not parts or not parts[0].isdigit():
            continue
        episode_id = parts[0]
        
        # 确保原始数据中存在该 episode_id
        if episode_id not in original_data_map:
            warnings.warn(f"Warning: Episode ID {episode_id} not found in original eval file. Skipping.")
            continue
            
        original_entry = original_data_map[episode_id]
        subdir_path = os.path.join(image_root, subdir_name)
        
        # 获取子目录中的所有图片
        image_files = [f for f in os.listdir(subdir_path) if f.endswith('.png')]
        
        for img_file in image_files:
            # 解析图片名称以获取 step_id
            try:
                step = int(img_file.split('.')[0].split('_')[1])
            except (IndexError, ValueError):
                warnings.warn(f"Warning: Could not parse step from image file {img_file}. Skipping.")
                continue

            # 从原始数据中获取对应的 step_pam 和 step_check_pam
            if step >= len(original_entry["step_check_pams"]):
                warnings.warn(f"Warning: Step {step} out of bounds for episode {episode_id}. Skipping.")
                continue

            step_check_pam = original_entry["step_check_pams"][step]
            step_pam = original_entry["step_pams"][step]
            step_instruction = original_entry["episode"]["step_instructions"][step]
            
            width, height = original_entry['width'], original_entry['height']
            h_bar, w_bar = smart_resize(height, width, max_pixels=max_pixels)
            
            system_prompt = "You are a helpful assistant."
            if thinking:
                system_prompt = "The screen is cut and reassembled with the background in front and the foreground in the back. You FIRST think about the reasoning process as an internal monologue and then provide the final answer.\nThe reasoning process MUST BE enclosed within <think> </think> tags.\nDuring the reasoning process, identify and state the sub-goal of the current step by enclosing it within <step> </step> tags."
            
            # 根据是否使用简化版prompt生成不同的tool_system_prompt
            if use_simplified_prompt:
                tool_system_prompt = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"mobile_use\", \"description\": \"Use a touchscreen to interact with a mobile device, and take screenshots.\\n* This is an interface to a mobile device with touchscreen. You can perform actions like clicking, typing, swiping, etc.\\n* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions.\\n* The screen's resolution is " + str(w_bar) + "x" + str(h_bar) + ".\\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.\", \"parameters\": {\"properties\": {\"action\": {\"description\": \"The action to perform. The available actions are:\\n* `key`: Perform a key event on the mobile device.\\n* `click`: Click the point on the screen.\\n* `long_press`: Press the point on the screen.\\n* `swipe`: Swipe from one point to another.\\n* `type`: Input text into the activated input box.\\n* `system_button`: Press the system button.\\n* `open`: Open an app on the device.\\n* `wait`: Wait for the change to happen.\\n* `terminate`: Terminate the current task.\", \"enum\": [\"key\", \"click\", \"long_press\", \"swipe\", \"type\", \"system_button\", \"open\", \"wait\", \"terminate\"], \"type\": \"string\"}}, \"required\": [\"action\"], \"type\": \"object\"}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": \"mobile_use\", \"arguments\": {\"action\": \"<action_type>\"}}\n</tool_call>"
                # tool_system_prompt = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"mobile_use\", \"description\": \"Use a touchscreen to interact with a mobile device, and take screenshots.\\n* This is an interface to a mobile device with touchscreen. You can perform actions like swiping, typing, clicking, etc.\\n* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions.\\n* The screen's resolution is " + str(w_bar) + "x" + str(h_bar) + ".\\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.\", \"parameters\": {\"properties\": {\"action\": {\"description\": \"The action to perform. The available actions are:\\n* `key`: Perform a key event on the mobile device.\\n* `click`: Click the point on the screen.\\n* `long_press`: Press the point on the screen.\\n* `swipe`: Swipe from one point to another.\\n* `type`: Input text into the activated input box.\\n* `system_button`: Press the system button.\\n* `open`: Open an app on the device.\\n* `wait`: Wait for the change to happen.\\n* `terminate`: Terminate the current task.\", \"enum\": [\"key\", \"click\", \"long_press\", \"swipe\", \"type\", \"system_button\", \"open\", \"wait\", \"terminate\"], \"type\": \"string\"}}, \"required\": [\"action\"], \"type\": \"object\"}}}\n</tools>\n\nPlease carefully consider what action to perform. For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": \"mobile_use\", \"arguments\": {\"action\": \"<action_type>\"}}\n</tool_call>"
            else:
                tool_system_prompt = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"mobile_use\", \"description\": \"Use a touchscreen to interact with a mobile device, and take screenshots.\\n* This is an interface to a mobile device with touchscreen. You can perform actions like clicking, typing, swiping, etc.\\n* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions.\\n* The screen's resolution is " + str(w_bar) + "x" + str(h_bar) + ".\\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.\", \"parameters\": {\"properties\": {\"action\": {\"description\": \"The action to perform. The available actions are:\\n* `key`: Perform a key event on the mobile device.\\n    - This supports adb's `keyevent` syntax.\\n    - Examples: \\\"volume_up\\\", \\\"volume_down\\\", \\\"power\\\", \\\"camera\\\", \\\"clear\\\".\\n* `click`: Click the point on the screen with coordinate (x, y).\\n* `long_press`: Press the point on the screen with coordinate (x, y) for specified seconds.\\n* `swipe`: Swipe from the starting point with coordinate (x, y) to the end point with coordinates2 (x2, y2).\\n* `type`: Input the specified text into the activated input box.\\n* `system_button`: Press the system button.\\n* `open`: Open an app on the device.\\n* `wait`: Wait specified seconds for the change to happen.\\n* `terminate`: Terminate the current task and report its completion status.\", \"enum\": [\"key\", \"click\", \"long_press\", \"swipe\", \"type\", \"system_button\", \"open\", \"wait\", \"terminate\"], \"type\": \"string\"}, \"coordinate\": {\"description\": \"(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=click`, `action=long_press`, and `action=swipe`.\", \"type\": \"array\"}, \"coordinate2\": {\"description\": \"(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=swipe`.\", \"type\": \"array\"}, \"text\": {\"description\": \"Required only by `action=key`, `action=type`, and `action=open`.\", \"type\": \"string\"}, \"time\": {\"description\": \"The seconds to wait. Required only by `action=long_press` and `action=wait`.\", \"type\": \"number\"}, \"button\": {\"description\": \"Back means returning to the previous interface, Home means returning to the desktop, Menu means opening the application background menu, and Enter means pressing the enter. Required only by `action=system_button`\", \"enum\": [\"Back\", \"Home\", \"Menu\", \"Enter\"], \"type\": \"string\"}, \"status\": {\"description\": \"The status of the task. Required only by `action=terminate`.\", \"type\": \"string\", \"enum\": [\"success\", \"failure\"]}}, \"required\": [\"action\"], \"type\": \"object\"}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"



            system_message = system_prompt + tool_system_prompt


            # 遍历所有先前步骤，构建当前任务进度。
            task_progress = []
            for n in range(step):
                if n < len(original_entry["step_pams"]):
                    task_progress.append(json.dumps(original_entry["step_pams"][n], ensure_ascii=False))

            if eval_type == 'low':
                user_message_template = "The user query:  {goal}\nCurrent step query: {step_instruction}\nTask progress (You have done the following operation on the current device): {task_progress}"
                user_message = user_message_template.format(
                    goal=original_entry["episode"]["goal"], 
                    step_instruction=step_instruction, 
                    task_progress=''.join([f'Step {n+1}: {tp}; ' for n, tp in enumerate(task_progress)])
                )
            elif eval_type == 'high':
                user_message_template = "The user query:  {goal}\nTask progress (You have done the following operation on the current device): {task_progress}"
                user_message = user_message_template.format(
                    goal=original_entry["episode"]["goal"], 
                    task_progress=''.join([f'Step {n+1}: {tp}; ' for n, tp in enumerate(task_progress)])
                )
            else:
                raise ValueError(f"Invalid eval type: {eval_type}")
            
            full_prompt = system_message + "\n\n" + user_message

            # 创建 AndroidControl 推理入口使用的统一样本字典
            job_dict = {
                'question_id': f"{episode_id}_{step}",
                'episode_id': episode_id,
                'image': os.path.join(subdir_name, img_file), # 修正图片路径
                'question': full_prompt,
                'dataset': 'android_control',
                'system_message': system_message,
                'width': width,
                'height': height,
                'resized_width': w_bar,
                'resized_height': h_bar,
                'check_pams': step_check_pam,
                'use_simplified_prompt': use_simplified_prompt,  # 添加标记
            }
            jobs.append(job_dict)

    return jobs
### --- [修改结束] ---

def parse_model_output(output: str, thinking: bool) -> str:
    """解析模型输出，提取工具调用JSON。"""
    pred = output
    if thinking and '</think>' in pred:
        pred = pred.split('</think>')[-1]
    
    if '<tool_call>' in pred:
        pred = pred.split('<tool_call>')[1]
    else:
        # Fallback for outputs that don't use <tool_call> tags properly
        # We need to be careful with this, but the original script had it.
        if '{"name": "mobile_use", "arguments":' in pred:
            pred = '{"name": "mobile_use", "arguments":' + pred.split('{"name": "mobile_use", "arguments":', 1)[1]
        else:
            return None # 无法解析，返回None
            
    if '</tool_call>' in pred:
        pred = pred.split('</tool_call>')[0]
    else:
        pred = pred.split("<conclusion>")[0]
        # Another fallback
        if '}}' in pred:
            pred = pred.rsplit('}}', 1)[0] + '}}'
        else:
            return None # 无法解析，返回None

    return pred.strip()

def parse_simplified_output(output: str, thinking: bool) -> str:
    """解析简化版prompt的输出，提取动作类型。"""
    pred = output.strip()
    if thinking and '</think>' in pred:
        pred = pred.split('</think>')[-1].strip()
    
    if '<tool_call>' in pred and '</tool_call>' in pred:
        # 提取tool_call标签内容
        tool_call_content = pred.split('<tool_call>')[1].split('</tool_call>')[0]
        try:
            parsed = json.loads(tool_call_content)
            if 'arguments' in parsed and 'action' in parsed['arguments']:
                action = parsed['arguments']['action']
                # 验证动作类型是否有效（与评估函数一致的7种）
                valid_actions = ['wait', 'system_button', 'type', 'open', 'swipe', 'long_press', 'click']
                if action in valid_actions:
                    return action
        except:
            pass
    
    # 如果到这里，说明JSON解析失败或格式不正确，返回None表示解析错误
    return None

def run_android_control_inference(args):
    """
    主评估函数，整合了数据加载、推理和评分。
    """
    set_seed(args.seed)

    print("--- Step 1: Generating AndroidControl jobs ---")
    jobs = generate_jobs_from_filtered_data(
        eval_file=args.eval_file,
        image_root=args.image_root,
        eval_type=args.eval_type,
        thinking=args.thinking,
        max_pixels=args.max_pixels,
        use_simplified_prompt=args.use_simplified_prompt
    )
    if args.limit is not None:
        jobs = jobs[:args.limit]
        print(f"Limit enabled: processing first {len(jobs)} AndroidControl jobs.")

    print("--- Step 2: Loading Qwen-VL model ---")
    model = Qwen2VLChat(
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        **build_qwen_chat_kwargs(args),
    )

    model.set_dump_image(qwen_dump_image_wrapper)


    print("--- Step 3: Running inference ---")
    ans_file = open(args.answers_file, "w")
    
    for job in tqdm(jobs, desc=f"Processing AndroidControl jobs"):
        try:
            # 准备输入给 Qwen2VLChat 的字典
            qwen_input_dict = {
                'image': os.path.join(args.image_root, job['image']),
                'question': job['question'],
                'task': args.dataset,
                'index': job['question_id'],
            }

            # 调用修正后的 build_prompt
            messages = model.build_prompt(qwen_input_dict, dataset='android_control')
            
            # 调用 generate
            response = model.generate(messages)
            
            job['llm_output'] = response
            ans_file.write(json.dumps(job) + '\n')
            ans_file.flush()

        except Exception as e:
            warnings.warn(f"Error during inference for job {job.get('question_id', 'N/A')}: {e}")
            traceback.print_exc()
            job['llm_output'] = f"Error: {e}"
            ans_file.write(json.dumps(job) + '\n')
            continue

    ans_file.close()
    print(f"\nInference completed. Raw results saved to {args.answers_file}")
    
    print("--- Step 4: Computing scores ---")
    if args.use_simplified_prompt:
        compute_scores_simplified(args, jobs)
    else:
        compute_scores(args, jobs)

    try:
        # 可以在这里执行一些收尾工作
        pass
    finally:
        finalize_qwen_chat_run(model)


def compute_scores_simplified(args, jobs: List[Dict]):
    """计算和打印评估分数 - 专门用于简化版prompt。"""
    type_match_num = 0
    error_num = 0
    action_type_stats = {}  # 统计各动作类型的准确率
    
    print("Using simplified prompt evaluation mode")
    
    for job in tqdm(jobs, desc='Computing scores (simplified)'):
        output = job.get('llm_output')
        if not output or 'Error' in output:
            error_num += 1
            continue

        current_check_pam = job['check_pams']
        gt_action = current_check_pam['action']
        
        # 初始化统计
        if gt_action not in action_type_stats:
            action_type_stats[gt_action] = {'total': 0, 'correct': 0}
        action_type_stats[gt_action]['total'] += 1

        try:
            pred_action_type = parse_simplified_output(output, thinking=args.thinking)
            if pred_action_type is None:
                error_num += 1
                continue
            
            # 构造简化的pred_action用于记录
            pred_action = {'action': pred_action_type}
            job['llm_prediction'] = pred_action
            
            # 只进行类型匹配评估
            type_match = evaluate_type_only(pred_action, current_check_pam)
            if type_match:
                type_match_num += 1
                action_type_stats[gt_action]['correct'] += 1
                job['type_match'] = True

        except Exception as e:
            warnings.warn(f"Error evaluating job {job.get('question_id', 'N/A')}: {e}")
            traceback.print_exc()
            error_num += 1
            continue
    
    # 打印结果
    print(f'Type_match_num: {type_match_num} / {len(jobs)} = {type_match_num/len(jobs)*100:.2f}%')
    print(f'Error num: {error_num}')
    
    # 打印各动作类型准确率
    print("\n=== Action Type Statistics ===")
    for action, stats in action_type_stats.items():
        acc = stats['correct'] / stats['total'] * 100 if stats['total'] > 0 else 0
        print(f"{action}: {stats['correct']}/{stats['total']} = {acc:.2f}%")
    
    res = {
        'total_jobs': len(jobs),
        'type_match_acc': type_match_num/len(jobs)*100 if len(jobs) > 0 else 0,
        'error_num': error_num,
        'evaluation_mode': 'simplified',
        'action_type_stats': action_type_stats
    }
    
    print(f"\n=== Summary ===")
    print(json.dumps({k: v for k, v in res.items() if k != 'action_type_stats'}, indent=2))
    
    # 保存结果
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = os.path.join(args.output_dir, args.model_path.split('/')[-1], 'android_control', args.eval_type)
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, f'scores_simplified_{timestamp}.json'), 'w') as f:
        json.dump(res, f, indent=2)
    
    # 过滤掉原始图像数据，保存精简版jobs
    jobs_to_save = []
    for job in jobs:
        job_copy = {
            'question_id': job.get('question_id'),
            'image_path': job.get('image'),
            'llm_output': job.get('llm_output'),
            'llm_prediction': job.get('llm_prediction'),
            'ground_truth_action': job.get('check_pams', {}).get('action'),
            'type_match': job.get('type_match', False),
            'use_simplified_prompt': True,
        }
        jobs_to_save.append(job_copy)

    with open(os.path.join(output_dir, f'jobs_simplified_{timestamp}.json'), 'w') as f:
        json.dump(jobs_to_save, f, indent=2)

def compute_scores(args, jobs: List[Dict]):
    """计算和打印评估分数。"""
    Type_match_num = 0
    Extact_match_num = 0
    click_match_num = 0
    all_click_num = 0
    error_num = 0
    
    for job in tqdm(jobs, desc='Computing scores'):
        output = job.get('llm_output')
        if not output or 'Error' in output:
            error_num += 1
            continue

        current_check_pam = job['check_pams']

        try:
            pred_json_str = parse_model_output(output, thinking=False) # 假设thinking模式已经处理
            if pred_json_str is None:
                error_num += 1
                continue
                
            pred_action = json.loads(pred_json_str)

            job['llm_prediction'] = pred_action
            
            # 使用新的类型匹配评估函数
            type_match = evaluate_type_only(pred_action, current_check_pam)
            
            # 保留原有的精确匹配评估（可选，用于对比）
            _, extact_match = evaluate_android_control_action(
                pred_action, current_check_pam, 
                job['width'], job['height'], 
                job['resized_width'], job['resized_height'], 
                pred_type='abs_resized', gt_type='original_resized'
            )

            if type_match:
                Type_match_num += 1
                job['type_match'] = True
            
            if extact_match:
                Extact_match_num += 1
                job['extact_match'] = True
                
            if extact_match and pred_action['action'] == 'click':
                click_match_num += 1
                
            if current_check_pam['action'] == 'click':
                all_click_num += 1

        except Exception as e:
            warnings.warn(f"Error evaluating job {job.get('question_id', 'N/A')}: {e}")
            traceback.print_exc()
            error_num += 1
            continue
            
    print('Type_match_num and Extact_match_num: ', Type_match_num, Extact_match_num, f'/ all = {len(jobs)}')
    print('click_match_num:', click_match_num, f'/ all = {all_click_num}')
    print('error num', error_num)

    res = {
        'total_jobs': len(jobs),
        'type_match_acc': Type_match_num/len(jobs)*100 if len(jobs) > 0 else 0,
        'extact_match_acc': Extact_match_num/len(jobs)*100 if len(jobs) > 0 else 0,
        'click_match_acc': click_match_num/all_click_num*100 if all_click_num > 0 else 0,
        'error_num': error_num,
    }
    
    print(json.dumps(res, indent=' '))

    # 保存结果
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = os.path.join(args.output_dir, args.model_path.split('/')[-1], 'android_control', args.eval_type)
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, f'scores_{timestamp}.json'), 'w') as f:
        json.dump(res, f, indent=2)
    
    # 过滤掉原始图像数据，保存精简版jobs
    jobs_to_save = []
    for job in jobs:
        job_copy = {
            'question_id': job.get('question_id'),
            'image_path': job.get('image'),
            'llm_output': job.get('llm_output'),
            'llm_prediction': job.get('llm_prediction'),
            'ground_truth': job.get('check_pams'),
            'type_match': job.get('type_match', False),
            'extact_match': job.get('extact_match', False)
        }
        jobs_to_save.append(job_copy)

    with open(os.path.join(output_dir, f'jobs_{timestamp}.json'), 'w') as f:
        json.dump(jobs_to_save, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qwen2/Qwen2.5-VL AndroidControl inference script")
    parser.add_argument("--model-path", type=str, required=True, help="Path to the Qwen-VL model.")
    parser.add_argument("--eval-file", type=str, required=True, default="./android_control_test.json", help="Path to the evaluation file.")
    parser.add_argument("--image-root", type=str, required=True, default="./android_control_images", help="Path to the image root directory.")
    parser.add_argument("--output-dir", type=str, required=True, default="./", help="Path to the output directory.")
    parser.add_argument("--eval-type", type=str, required=True, choices=['high', 'low'], help="Evaluation type.")
    parser.add_argument("--thinking", action='store_true', help="Enable thinking mode.")
    parser.add_argument("--use-simplified-prompt", action='store_true', default=True)
    parser.add_argument("--answers-file", type=str, default="android_control_answers.jsonl", help="Output JSONL file for results.")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条实际评测样本；用于小规模重构前后验证。")
    
    # Qwen2/Qwen2.5-VL 通用生成参数
    parser.add_argument("--temperature", type=float, default=0.00)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible results.")
    parser.add_argument("--max-pixels", type=int, default=6400*28*28, help="Maximum number of pixels for image resizing.")
    parser.add_argument("--min-pixels", type=int, default=1280*28*28, help="Minimum number of pixels for image resizing.")
    add_vlmcache_args(parser, default_dataset="android_control")

    args = normalize_vlmcache_args(parser.parse_args())
    print(args)
    run_android_control_inference(args)
