import json
import copy
import argparse
import torch
import torch.distributed as dist
import time
import traceback
import os
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.utils import gather_object, InitProcessGroupKwargs
from datetime import timedelta
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel

from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, GeneratingArguments
# from llamafactory.chat.hf_engine import HuggingfaceEngine
# from llamafactory.chat import ChatModel

import agent_utils
from agent_utils import agentic_run_batch, TextOnlyProcessor

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def run_stage_0(pbar, system_prompt_dict, processor, model, patients, no_need_corr, use_llmfac):
    stage = 's0-shexiang'
    valid_patients = []
    for p in patients: 
        if p['stage'] == 0: valid_patients.append(p)
    if len(valid_patients) != 0:
        pbar.set_postfix(stage=f"processing stage: {stage if no_need_corr else stage + "-ref"}")
        curr_msg = system_prompt_dict[stage]
        status = agentic_run_batch(stage, curr_msg, processor, model, valid_patients, img_is_valid=True, use_llmfac=use_llmfac)
        if status != "SUCCESS": raise ValueError(f"在阶段 {stage if no_need_corr else stage + "-ref"} 的批量推理中检测到错误。错误信息：{status}")
    for p in patients:
        if p['stage'] < 1: p['stage'] = 1


def run_stage_1(pbar, system_prompt_dict, processor, model, patients, no_need_corr, use_llmfac):
    stage = 's1-zhengzhuang'
    valid_patients = []
    for p in patients: 
        if p['stage'] == 1: valid_patients.append(p)
    if len(valid_patients) != 0:
        pbar.set_postfix(stage=f"processing stage: {stage if no_need_corr else stage + "-ref"}")
        dyn_mem = [agent_utils.DYNAMIC_MEMORY[p['id']][-1]['s0-shexiang']['core_memory'] for p in valid_patients]
        curr_msg = system_prompt_dict[stage]
        status = agentic_run_batch(stage, curr_msg, processor, model, valid_patients, dyn_mem, use_llmfac=use_llmfac)
        if status != "SUCCESS": raise ValueError(f"在阶段 {stage if no_need_corr else stage + "-ref"} 的批量推理中检测到错误。错误信息：{status}")
    for p in patients:
        if p['stage'] < 2: p['stage'] = 2   # 检查 stage 状态，避免在 self-reflection 中更高 stage 的也被置为当前 stage


def run_stage_2(pbar, system_prompt_dict, processor, model, patients, no_need_corr, use_llmfac):
    stage = ['s2-xushi', 's2-hanre', 's2-biaoli']
    valid_patients = []
    for p in patients: 
        if p['stage'] == 2: valid_patients.append(p)
    if len(valid_patients) != 0:
        for s in stage:
            pbar.set_postfix(stage=f"processing stage: {s if no_need_corr else s + "-ref"}")
            dyn_mem = [agent_utils.DYNAMIC_MEMORY[p['id']][-1]['s1-zhengzhuang']['core_memory'] for p in valid_patients]
            curr_msg = system_prompt_dict[s]
            status = agentic_run_batch(s, curr_msg, processor, model, valid_patients, dyn_mem, use_llmfac=use_llmfac)
            if status != "SUCCESS": raise ValueError(status, f"在阶段 {s if no_need_corr else s + "-ref"} 的批量推理中检测到错误。错误信息：{status}")
    for p in patients: 
        if p['stage'] < 3: p['stage'] = 3


def run_stage_3(pbar, system_prompt_dict, processor, model, patients, no_need_corr, use_llmfac):
    stage = 's3-caipan'
    valid_patients = []
    for p in patients: 
        if p['stage'] == 3: valid_patients.append(p)
    if len(valid_patients) != 0:
        pbar.set_postfix(stage=f"processing stage: {stage if no_need_corr else stage + "-ref"}")
        dyn_mem = [
            (agent_utils.DYNAMIC_MEMORY[p['id']][-1]['s2-xushi']['core_memory'] + "\n\n" 
            + agent_utils.DYNAMIC_MEMORY[p['id']][-1]['s2-hanre']['core_memory'] + "\n\n" 
            + agent_utils.DYNAMIC_MEMORY[p['id']][-1]['s2-biaoli']['core_memory']) for p in valid_patients
        ]
        curr_msg = system_prompt_dict[stage]
        status = agentic_run_batch(stage, curr_msg, processor, model, valid_patients, dyn_mem, use_llmfac=use_llmfac)
        if status != "SUCCESS": raise ValueError(f"在阶段 {stage if no_need_corr else stage + "-ref"} 的批量推理中检测到错误。错误信息：{status}")
    for p in patients: 
        if p['stage'] < 4: p['stage'] = 4


def run_stage_4(pbar, system_prompt_dict, processor, model, patients, no_need_corr, use_llmfac):
    stage = 's4-medicine'
    valid_patients = []
    for p in patients: 
        if p['stage'] == 4: valid_patients.append(p)
    if len(valid_patients) != 0:
        pbar.set_postfix(stage=f"processing stage: {stage if no_need_corr else stage + "-ref"}")
        # bug：将 for p in patients 改为 for p in valid_patients，先前的设置会导致 self-ref stage 4 阶段混入其他患者的信息。
        dyn_mem = []
        for p in valid_patients:
            dyn_mem.append(agent_utils.DYNAMIC_MEMORY[p['id']][-1]['s3-caipan']['core_memory'])
            if p['id'] == "patient_323739": 
                for _ in range(3): print(agent_utils.DYNAMIC_MEMORY[p['id']][-1]['s3-caipan']['core_memory'])
        curr_msg = system_prompt_dict[stage]
        status = agentic_run_batch(stage, curr_msg, processor, model, valid_patients, dyn_mem, use_llmfac=use_llmfac)
        if status != "SUCCESS": raise ValueError(f"在阶段 {stage if no_need_corr else stage + "-ref"} 的批量推理中检测到错误。错误信息：{status}")
    for p in patients: 
        if p['stage'] < 5: p['stage'] = 5


def run_self_reflection(pbar, system_prompt_dict, processor, model, patients, use_llmfac):
    stage = 's5-reflection'
    valid_patients = []
    for p in patients: 
        if p['stage'] == 5: valid_patients.append(p)
    if len(valid_patients) != 0:
        pbar.set_postfix(stage=f"processing stage: {stage}")
        dyn_mem = []
        for p in valid_patients:
            zhengzhuang = "症状判断：\n" + agent_utils.DYNAMIC_MEMORY[p['id']][-1]['s1-zhengzhuang']['core_memory'].replace("经过评估，患者的主要症状和次要症状如下：\n", "") + "\n\n"
            zhenghou = agent_utils.DYNAMIC_MEMORY[p['id']][-1]['s3-caipan']['core_memory'] + "\n\n"
            yaowu = agent_utils.DYNAMIC_MEMORY[p['id']][-1]['s4-medicine']['core_memory'].partition("\n\n药物名称列表")[0].replace("基础方推荐及其加减：", "治疗基础方推荐：")
            dyn_mem.append(zhengzhuang + zhenghou + yaowu)
        curr_msg = system_prompt_dict[stage]
        status = agentic_run_batch(stage, curr_msg, processor, model, valid_patients, dyn_mem, use_llmfac=use_llmfac, self_reflection=True)
        if status != "SUCCESS": raise ValueError(f"在阶段 {stage} 的批量推理中检测到错误。错误信息：{status}")
    else: print('no entities for self reflection.')
    for p in patients: 
        if p['stage'] < 6: return False

    return True


def deploy_main(user_choice, batch_size=4, enable_reflection=False, ref_loop=1, model_name="", peft_path=None, patient_info_path="", is_customized=True, use_llmfac=True):
    # 1. 指定模型名称或本地路径
    prompt_path = './prompt_original.json' if is_customized else './prompt_non_agent.json'
    with open(prompt_path, 'r', encoding='utf-8') as f:
        system_prompt_dict = json.load(f)
    
    print(f"正在加载模型和分词器: {model_name}...    模型类型: {'VisualLM' if 'TCM' in model_name else 'CausalLM'}    定制化模式: {'开启' if is_customized else '关闭'}")
    timeout_kwargs = InitProcessGroupKwargs(timeout=timedelta(hours=6))
    accelerator = Accelerator(kwargs_handlers=[timeout_kwargs])
    
    # 2. 加载分词器和模型
    if "TCM" in model_name:
        processor = AutoProcessor.from_pretrained(model_name)
        tokenizer = processor.tokenizer
        if use_llmfac:
            data_args = DataArguments(
                template="qwen3_5_nothink",
                enable_thinking=False,
            )
            template = get_template_and_fix_tokenizer(
                tokenizer,
                data_args
            )
        model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map={"": accelerator.device}
        )

    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        processor = TextOnlyProcessor(tokenizer)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map={"": accelerator.device},
            dtype='auto',
        )

    if peft_path is not None:
        print(f"正在加载 PEFT 权重: {peft_path}...")
        model = PeftModel.from_pretrained(model, peft_path, torch_dtype="auto")
        model = model.merge_and_unload()

    # model = accelerator.prepare(model)
    tokenizer.padding_side = "left" 
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    
    print("模型加载完成！")

    patient_info = dict()
    if user_choice == "1":
        with open(patient_info_path, 'r', encoding='utf-8') as f:
            patient_info_dict = json.load(f)

        # 将 patient_info 转换为列表形式，以便在多进程中进行切片
        patient_info = []
        for patient_id, patient in patient_info_dict.items():
            patient_info.append(
                {
                    "id": patient_id,
                    "info": patient['info'],
                    "img_path": patient['img_path'],
                    "stage": 0,  # 初始为 0，数字代表下一需要进行的 stage。此值大于 5 时则代表该 patient 已经完成所有 stage 并且通过了 self-ref 校验。
                    "reflection":{
                        "ref_stage": 6,  # 默认不需要 reflection
                        "ref_message": ""
                    }
                }
            )
        # debug
        patient_info = patient_info[:100]  # 仅用于调试，限制处理前 20 个患者信息

        # 批量处理模式下，准备并行化推理
        num_processes = accelerator.num_processes
        process_index = accelerator.process_index
        data_chunk = patient_info[process_index :: num_processes]
        pbar = tqdm(range(0, len(data_chunk), batch_size), desc=f"GPU {accelerator.process_index}", position=accelerator.process_index)
        for i in pbar:
            curr_ref_loop = ref_loop
            patients = data_chunk[i : i + batch_size]
            no_need_correction = True
            try:
                while 1:
                    run_stage_0(pbar, system_prompt_dict, processor, model, patients, no_need_correction, use_llmfac)
                    run_stage_1(pbar, system_prompt_dict, processor, model, patients, no_need_correction, use_llmfac)
                    run_stage_2(pbar, system_prompt_dict, processor, model, patients, no_need_correction, use_llmfac)
                    run_stage_3(pbar, system_prompt_dict, processor, model, patients, no_need_correction, use_llmfac)
                    run_stage_4(pbar, system_prompt_dict, processor, model, patients, no_need_correction, use_llmfac)

                    if not enable_reflection or curr_ref_loop == 0: 
                        break
                    no_need_correction = run_self_reflection(pbar, system_prompt_dict, processor, model, patients, use_llmfac)
                    curr_ref_loop -= 1
                    if no_need_correction is True: 
                        break

            except Exception as e:
                error_state = {
                    "batch_start_index": i,
                    "process_index": accelerator.process_index,
                    "error_detail": str(e),
                    "traceback": traceback.format_exc(),
                    "failed_patient_ids": [p['id'] for p in patients]
                }
                error_log_file = f"./errors/error_states_gpu_{accelerator.process_index}.json"
                with open(error_log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(error_state, ensure_ascii=False) + "\n")
                continue
        
        gathered_memory_list = gather_object([agent_utils.DYNAMIC_MEMORY])
        if accelerator.is_main_process:
            merged_memory = {}
            for mem_dict in gathered_memory_list:
                merged_memory.update(mem_dict)
            time_str = time.strftime("%Y-%m%d-%H%M", time.localtime())
            with open(f"memory_bank_{time_str}_raw.json", "w", encoding="utf-8") as f1:
                json.dump(merged_memory, f1, indent=2, ensure_ascii=False)
            print(f"\n处理完成，已将动态记忆存储到 memory_bank_{time_str}.json 文件中。")

            final_memory = {}
            for k, v in merged_memory.items():
                final_memory[k] = v[-1]
            with open(f"memory_bank_{time_str}_final.json", "w", encoding="utf-8") as f2:
                json.dump(final_memory, f2, indent=2, ensure_ascii=False)
            print(f"\n处理完成，已将最终动态记忆存储到 memory_bank_{time_str}_final.json 文件中。")

    elif user_choice == "2":
        print('coming soon.')
    else:
        print('已结束当前流程。')


if __name__ == "__main__":
    # user_choice = input('请确定输入模式。按 1：文件批量处理模式，按 2：终端输入模式，其余按键退出。\n')

    # 创建参数解析器
    parser = argparse.ArgumentParser(description="多 GPU 批量推理脚本")
    
    # 设定接受的参数
    parser.add_argument("--batch_size", type=int, default=1, help="每个 GPU 的 Batch Size")
    parser.add_argument("--self_reflection", type=bool, default=False, help="开启 self-reflection 模式")
    parser.add_argument("--user_choice", type=str, default="1", help="1: 文件批量处理模式，2: 终端输入模式（TODO），其他按键退出")
    parser.add_argument("--ref_loop", type=int, default=1, help="self-reflection 轮数")
    parser.add_argument("--model_path", type=str, default="/media/data3/huangjunj/pretrained_models/FreedomIntelligence/ShizhenGPT-32B-LLM", help="Base 模型路径")
    parser.add_argument("--peft_path", type=str, default=None, help="PEFT 路径")
    parser.add_argument("--patient_info", type=str, default="./patient_info_text.json", help="患者信息文件路径")
    parser.add_argument("--is_customized", type=bool, default=False, help="将会影响输入的 prompt 样式。False 为兼容非微调模型的样式。对于 TCM 模型建议设置为 True。")
    parser.add_argument("--use_llmfac_template", type=bool, default=False, help="使用 HF 或者 llmfac 的模板。对于 TCM-9B 模型建议设置为 True。")

    # 解析命令行传入的参数
    args = parser.parse_args()

    print(f"🔧 当前配置: Batch Size = {args.batch_size}, 自我反思模式 = {args.self_reflection}, 推理模式 = {"LLMFAC" if args.use_llmfac_template else "HF"}")
    deploy_main(
        user_choice=args.user_choice, 
        batch_size=args.batch_size, 
        enable_reflection=args.self_reflection, 
        ref_loop=args.ref_loop, 
        model_name=args.model_path, 
        peft_path=args.peft_path, 
        patient_info_path=args.patient_info, 
        is_customized=args.is_customized,
        use_llmfac=args.use_llmfac_template
    )
    if dist.is_initialized():
        dist.destroy_process_group()

# shizhengpt-7b: /media/data3/huangjunj/pretrained_models/FreedomIntelligence/ShizhenGPT-7B-LLM
# shizhengpt-32b: /media/data3/huangjunj/pretrained_models/FreedomIntelligence/ShizhenGPT-32B-LLM (in node 22)
# my-4b: /media/data3/huangjunj/LlamaFactory/saves/TCM-VL-4B-Agentic
# my-9b: /media/data3/huangjunj/LlamaFactory/saves/TCM-VL-9B-Agentic

# CUDA_VISIBLE_DEVICES=0 accelerate launch --num_processes 1 deploy_multi.py
# CUDA_VISIBLE_DEVICES=0 ./run.sh --batch_size 8
# 在 A6000 上进行 4B 试验，bsz 开到 32 的情况下 VRAM 最大占用约 28G，大约 6 分钟一个 batch。按照这种速度计算 8 卡集群一小时大约可以处理 2500 例。
# 4B：在 RTX3090 上 bsz 16 在后期 VRAM 很极限。设置为 12 比较合适。4 卡的情况下 2500 例跑了 3h 7min。
# 9B：在 A6000 上 bsz 20 比较合适，VRAM 占用 46-47G。2 卡的情况下 2500 例跑了 4h 56min。

# 9b：使用 nothink 系列模板可以稳定输出。但 4b 因为训练比较混乱，所以考虑其他方法。