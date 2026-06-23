import os
import sys
import json
import argparse
from tqdm import tqdm
import warnings
import shortuuid
import traceback
import math
from vlmcache.config import (
    CACHE_MODE_WRITE_ONLY,
)
from vlmcache.cli import add_vlmcache_args, normalize_vlmcache_args
from vlmcache.runtime import build_qwen_chat_kwargs, finalize_qwen_chat_run

# Qwen2/Qwen2.5-VL 通用推理入口依赖。
try:
    from qwen2_vl.model import Qwen2VLChat
    from dataset_utils import dump_image
except ImportError as e:
    print(f"Error importing Qwen2/Qwen2.5-VL inference modules: {e}")
    print("Please ensure 'qwen2_vl.model', 'qwen_vl_utils', and 'dataset_utils' are correctly configured in your PYTHONPATH or located in the same directory.")
    sys.exit(1)

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


def run_pope_inference(args):
    """
    Run inference on the POPE dataset using the selected Qwen2/Qwen2.5-VL model,
    producing output compatible with LLaVA's eval_pope.py.
    """
    print(f"Loading questions from {args.question_file}")
    questions = []
    with open(os.path.expanduser(args.question_file), 'r') as f:
        for line in f:
            questions.append(json.loads(line))

    # Splitting logic (as in LLaVA, potentially for distributed eval)
    def split_list(lst, n):
        chunk_size = math.ceil(len(lst) / n)
        return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]

    def get_chunk(lst, n, k):
        chunks = split_list(lst, n)
        return chunks[k]

    # Apply chunking if specified (otherwise, num_chunks=1, chunk_idx=0 means all data)
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    # POPE 只评估 random 类别。先过滤再 offset/limit，保证 --offset/--limit
    # 都表示 random 子集内的实际推理样本位置，便于做 1-400/401-800 非重叠验证。
    questions = [q for q in questions if q.get('category') == 'random']
    if args.offset:
        questions = questions[args.offset:]
    if args.limit is not None:
        questions = questions[:args.limit]
    print(f"Total questions to process (after chunking): {len(questions)}")

    img_root = os.path.expanduser(args.image_folder)
    os.makedirs(os.path.dirname(args.answers_file), exist_ok=True)

    def qwen_dump_image_wrapper(line_dict_from_model):
        # POPE 入口负责绑定图片根目录，Qwen2VLChat 只关心单样本图片路径。
        return dump_image(line_dict_from_model, img_root)


    # Set up CoT prompt
    cot_prompt = ""
    if args.use_cot:
        cot_prompt = args.cot_prompt if args.cot_prompt else " If you are uncertain or the problem is too complex, make a reasoned guess based on the information provided. Avoid repeating steps indefinitely—provide your best guess even if unsure. Determine whether to think step by step based on the difficulty of the question, considering all relevant information before answering."
        print(f"Using CoT prompt: {cot_prompt}")

    # Initialize Qwen2VLChat model
    print(f"Loading Qwen-VL model from {args.model_path}")
    model = Qwen2VLChat(
        min_pixels=576*28*28,
        max_pixels=5120*28*28,
        **build_qwen_chat_kwargs(args),
    )
    # 数据集入口负责解析图片路径，模型封装只接收标准 image + question 消息。
    model.set_dump_image(qwen_dump_image_wrapper)

    if args.cache_mode == CACHE_MODE_WRITE_ONLY:
        # write_only 是离线缓存准备阶段，可按图片去重；read_only/read_load 必须逐问题推理。
        processed_images = set()
    # Run inference
    ans_file = open(args.answers_file, "w")
    for i, q_line in tqdm(enumerate(questions), total=len(questions), desc="Running inference"):
        try:

            if args.cache_mode == CACHE_MODE_WRITE_ONLY:
                current_image_filename = q_line['image']
        
                # 首先检查图片是否已经处理过，或者类别是否不是 'random'
                if current_image_filename in processed_images:
                    continue # 如果图片已处理，则不将其添加到待处理列表中       
                processed_images.add(current_image_filename)

            # if i > 3030:
            #     break

            image_filename = q_line["image"]
            question_text = q_line["text"]
            # question_text = q_line["text"] + "Answer the question in the format 'The answer is: [a single word or phrase]."
            question_id = q_line["question_id"]

            # Construct input dict for Qwen2VLChat.build_prompt
            qwen_input_dict = {
                'image_path': os.path.join(img_root, image_filename), # Full path to the image
                'question': question_text,
                'task': 'pope',
                'index': question_id
            }

            # 使用当前三数据集共用的 image + question prompt 构造逻辑。
            messages = model.build_prompt(qwen_input_dict, dataset=args.dataset)

            # Add CoT prompt if enabled
            if args.use_cot and len(messages) > 0 and messages[-1]['type'] == 'text':
                messages[-1]['value'] += cot_prompt

            # Generate response
            response = model.generate(messages)

            print(f"output is: {response}")

            # Prepare result in LLaVA's answers.jsonl format
            ans_id = shortuuid.uuid()
            result_entry = {
                "question_id": question_id,
                "prompt": question_text,
                "text": response,
                "answer_id": ans_id,
                "model_id": args.model_path.split('/')[-1],
                "metadata": {}
            }
            ans_file.write(json.dumps(result_entry) + '\n')
            ans_file.flush()

        except Exception as e:
            warnings.warn(f"Error processing question ID {q_line.get('question_id', 'N/A')}, Image: {q_line.get('image', 'N/A')}. Error: {e}")
            traceback.print_exc()
            continue

    ans_file.close()
    print(f"Inference completed. Results saved to {args.answers_file}")


    try:
        # 可以在这里执行一些收尾工作
        pass
    finally:
        finalize_qwen_chat_run(model)
    




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qwen2/Qwen2.5-VL POPE inference script")

    parser.add_argument("--model-path", type=str, required=True, help="Path to the Qwen-VL model")
    parser.add_argument("--image-folder", type=str, required=True, help="Path to the folder containing POPE images.")
    parser.add_argument("--question-file", type=str, required=True, help="Path to the POPE question JSONL file.")
    parser.add_argument("--answers-file", type=str, default="pope_answers.jsonl", help="Output file path for generated answers.")

    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=0.001)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=128)

    parser.add_argument("--use-cot", action="store_true")
    parser.add_argument("--cot-prompt", type=str, default="")

    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0, help="跳过 POPE random 子集前 N 条实际评测样本。")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条实际评测样本；用于小规模重构前后验证。")

    add_vlmcache_args(parser, default_dataset="pope")

    args = normalize_vlmcache_args(parser.parse_args())

    run_pope_inference(args)
