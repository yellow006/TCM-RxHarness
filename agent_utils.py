import re
import torch
import os
import copy
import json
from PIL import Image
import traceback
from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments

DYNAMIC_MEMORY = dict()
"""memory management structure:
DYNAMIC_MEMORY = {
    "patient_id": [{
        "s1-zhengzhuang": {
            "prompt": "[prompt for this stage]",
            "full_response": "[vanilla response]",
            "core_memory": "[memory for next stage]"
        },
        "s2-biaoli": {
            "prompt": "[prompt for this stage]",
            "full_response": "[vanilla response]",
            "core_memory": "[memory for next stage]"
        },
        "s2-xushi": {
            "prompt": "[prompt for this stage]",
            "full_response": "[vanilla response]",
            "core_memory": "[memory for next stage]"
        },
        "s2-hanre": {
            "prompt": "[prompt for this stage]",
            "full_response": "[vanilla response]",
            "core_memory": "[memory for next stage]"
        },
        "s3-caipan": {
            "prompt": "[prompt for this stage]",
            "full_response": "[vanilla response]",
            "core_memory": "[memory for next stage]"
        },
        "s4-medicine": {
            "prompt": "[prompt for this stage]",
            "full_response": "[vanilla response]",
            "core_memory": "[memory for next stage]"
        }
    },
    ...]
}
"""


DATA_ARGS = DataArguments(
    template="qwen3_5_nothink",
    enable_thinking=False,
)


class TextOnlyProcessor:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


def memory_management(stage, messages, patient, response):
    patient_id = patient['id']

    if stage == 's0-shexiang':
        prompt = messages[-1]['content'][-1]['text']
    else:
        prompt = messages[-1]['content']

    # 为了兼容 self-ref，将 DYN_MEM 中每个 patient 的信息改写为 list，最后一个为最新的信息，即 [original_info, self_ref_info_1, self_ref_info_2, ...]
    # 该 List 的每个元素都是 dict，其中包含 s0 - ref 的推理轨迹。
    # 先前的则作为对照的推理轨迹。
    if patient_id not in DYNAMIC_MEMORY:
        DYNAMIC_MEMORY[patient_id] = [dict()]
    
    if stage not in DYNAMIC_MEMORY[patient_id][-1]:
        DYNAMIC_MEMORY[patient_id][-1][stage] = dict()

    try:
        if stage == 's0-shexiang':
            DYNAMIC_MEMORY[patient_id][-1][stage]["prompt"] = prompt 
            DYNAMIC_MEMORY[patient_id][-1][stage]["img_path"] = patient['img_path']
            DYNAMIC_MEMORY[patient_id][-1][stage]["full_response"] = response
            if response != "":
                # 将识别到的舌苔脉象信息加入患者信息中，以供后续推理。
                new_info = patient['info'].replace("舌苔脉象：无\n", "")
                patient['info'] = (new_info + "对患者舌像图片进行额外分析，舌象为：" + 
                                   response.replace("\n", "").replace("：", "") + "\n")
            DYNAMIC_MEMORY[patient_id][-1][stage]["core_memory"] = ""
            
        if stage == "s1-zhengzhuang":
            DYNAMIC_MEMORY[patient_id][-1][stage]["prompt"] = prompt
            DYNAMIC_MEMORY[patient_id][-1][stage]["full_response"] = response
            DYNAMIC_MEMORY[patient_id][-1][stage]["core_memory"] = "经过评估，患者的主要症状和次要症状如下：\n主要症状：" + response.replace("*", "").split("主要症状：", 1)[-1]

        if stage in ["s2-biaoli", "s2-xushi", "s2-hanre"]:
            DYNAMIC_MEMORY[patient_id][-1][stage]["prompt"] = prompt
            DYNAMIC_MEMORY[patient_id][-1][stage]["full_response"] = response
            if stage == "s2-biaoli":
                DYNAMIC_MEMORY[patient_id][-1][stage]["core_memory"] = "表证与里证分析如下：" + response.replace("*", "").split("总结：", 1)[-1]
            elif stage == "s2-xushi":
                DYNAMIC_MEMORY[patient_id][-1][stage]["core_memory"] = "实证与虚证分析如下：" + response.replace("*", "").split("总结：", 1)[-1]
            else:
                DYNAMIC_MEMORY[patient_id][-1][stage]["core_memory"] = "寒证与热证分析如下：" + response.replace("*", "").split("总结：", 1)[-1]

        if stage == "s3-caipan":
            DYNAMIC_MEMORY[patient_id][-1][stage]["prompt"] = prompt
            DYNAMIC_MEMORY[patient_id][-1][stage]["full_response"] = response
            tmp_core_mem = response.replace("*", "")
            zhenghou = re.search(r"最终辨证结果：(.*?)二、", tmp_core_mem, flags=re.DOTALL).group(1)
            zhiliao = tmp_core_mem.split("治疗原则：", 1)[-1]
            DYNAMIC_MEMORY[patient_id][-1][stage]["core_memory"] = "辨证结果：" + zhenghou + "治疗原则：" + zhiliao

        if stage == "s4-medicine":
            DYNAMIC_MEMORY[patient_id][-1][stage]["prompt"] = prompt
            DYNAMIC_MEMORY[patient_id][-1][stage]["full_response"] = response
            tmp_core_mem = response.replace("*", "").replace("#", "")
            jichufang = re.search(r"基础方推荐及其加减(.*?)二、推荐及加减理由", tmp_core_mem, flags=re.DOTALL).group(1).replace("：", "")
            medicine = tmp_core_mem.split("药物名称列表", 1)[-1].replace("：", "")
            DYNAMIC_MEMORY[patient_id][-1][stage]["core_memory"] = "基础方推荐及其加减：" + jichufang + "药物名称列表：" + medicine

        if stage == 's5-reflection':
            DYNAMIC_MEMORY[patient_id][-1][stage]["prompt"] = prompt
            DYNAMIC_MEMORY[patient_id][-1][stage]["raw_reflection"] = response
            DYNAMIC_MEMORY[patient_id][-1][stage]["reflection"] = patient['reflection']  # 此时 patient['reflection'] 是一个 dict，包含 ref_stage & message
            if isinstance(response, str):
                return "Error: " + response

            # 创建一个新的 dict 实例，用于 self-ref 之后的推理。
            if patient['reflection']['ref_stage'] < 6:
                dict_for_ref = copy.deepcopy(DYNAMIC_MEMORY[patient_id][-1])
                for key, value in dict_for_ref.items():
                    stage_idx = int(re.findall(r'\d+', key)[0])
                    if stage_idx >= patient['reflection']['ref_stage']:
                        value.clear()        # 保留 reflection 之前的内容，清空当前以及之后的内容
                DYNAMIC_MEMORY[patient_id].append(dict_for_ref)

    except Exception as e:
        print(f"在阶段 {stage} 的动态记忆管理中出现错误，患者 ID：{patient_id}。错误信息：{e}")
        DYNAMIC_MEMORY[patient_id][-1][stage]["prompt"] = prompt
        DYNAMIC_MEMORY[patient_id][-1][stage]["full_response"] = response
        DYNAMIC_MEMORY[patient_id][-1][stage]["core_memory"] = "Error: " + str(e)
        return "Error: " + str(e)

    return "SUCCESS"


def get_visual_batch(messages, processor, model, patients, use_llmfac):
    # 单纯判断图像，不涉及患者信息处理。处理后的信息安插在 DYNAMIC_MEMORY 上进行后续处理。
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token is None: processor.tokenizer.pad_token = processor.tokenizer.eos_token

    if use_llmfac:
        processor.tokenizer.chat_template = None
        processor.chat_template = None
        lf_template = get_template_and_fix_tokenizer(processor.tokenizer, DATA_ARGS)
        processor.chat_template = processor.tokenizer.chat_template
        stop_ids = lf_template.get_stop_token_ids(processor.tokenizer)
    else:
        stop_ids = model.generation_config.eos_token_id

    think_id = processor.tokenizer.convert_tokens_to_ids("<think>")
    end_think_id = processor.tokenizer.convert_tokens_to_ids("</think>")

    valid_visual_index = []
    response = ["" for _ in range(len(patients))]
    for patient in patients:
        # 检测是否存在图像路径
        if os.path.isfile(patient['img_path']):
            # TODO: 如果有路径则进一步检查是否已有图像描述
            valid_visual_index.append([patient['id'], patient['img_path']])
    try:
        if len(valid_visual_index) == 0 or isinstance(processor, TextOnlyProcessor): 
            # print('no valid images.')
            return response

        batch_imgs = [Image.open(v[-1]).convert("RGB") for v in valid_visual_index]
        msg_template = messages[0]
        batch_txt_prompts = [processor.apply_chat_template(copy.deepcopy(msg_template), tokenize=False, add_generation_prompt=True) for _ in range(len(valid_visual_index))]
        model_inputs = processor(text=batch_txt_prompts, images=batch_imgs, return_tensors="pt", padding=True).to(model.device)
        assert len(batch_imgs)==len(batch_txt_prompts), "mismatch between images and prompts."

        with torch.no_grad():
            outputs = model.generate(**model_inputs, 
                                     do_sample=False, 
                                     max_new_tokens=100, 
                                     pad_token_id=processor.tokenizer.pad_token_id,
                                     eos_token_id=stop_ids,
                                     bad_words_ids=[[think_id],[end_think_id],] if think_id is not None else None,)

        input_length = model_inputs.input_ids.shape[1]
        generated_tokens = outputs[:, input_length:]
        decoded_responses = processor.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        # print('response: ', decoded_responses)

        response_id = 0
        for i in range(len(patients)):
            if patients[i]['id'] in [v[0] for v in valid_visual_index]:   # 在无图 / 有图的 patients 混合中，将 response 对齐那些有图像输入的 Patient
                if "非舌像" not in decoded_responses[response_id]: 
                    response[i] = decoded_responses[response_id]    # 对非标准舌像图像输入进行处理
                response_id += 1

    except Exception:
        traceback.print_exc()
        error_msg = traceback.format_exc()
        response = "Error: " + error_msg

    return response


def generate_text_batch(stage, messages, tokenizer, model, use_llmfac):
    # 替换为 llamafactory 中的 qwen3_5_nothink 模板
    tokenizer.padding_side = "left" 
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    if use_llmfac:
        tokenizer.chat_template = None
        lf_template = get_template_and_fix_tokenizer(tokenizer, DATA_ARGS)
        stop_ids = lf_template.get_stop_token_ids(tokenizer)
    else:
        stop_ids = model.generation_config.eos_token_id

    think_id = tokenizer.convert_tokens_to_ids("<think>")
    end_think_id = tokenizer.convert_tokens_to_ids("</think>")

    try:
        batch_prompts = [tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in messages]
        model_inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, add_special_tokens=False).to(model.device)

        # Generate text
        with torch.no_grad():
            if 's3' in stage or 's4' in stage:
                outputs = model.generate(**model_inputs, 
                                        do_sample=True, 
                                        max_new_tokens=1536,
                                        temperature=0.25 if 's4' in stage else 0.15,
                                        top_p=0.8,
                                        repetition_penalty=1.075 if 's4' in stage else 1,
                                        eos_token_id=stop_ids,
                                        pad_token_id=tokenizer.pad_token_id,
                                        bad_words_ids=[[think_id],[end_think_id],] if think_id is not None else None,)
            else:
                outputs = model.generate(**model_inputs, 
                                        max_new_tokens=1536,
                                        do_sample=False, 
                                        eos_token_id=stop_ids,
                                        pad_token_id=tokenizer.pad_token_id,
                                        bad_words_ids=[[think_id],[end_think_id],] if think_id is not None else None,)

        input_length = model_inputs.input_ids.shape[1]
        generated_tokens = outputs[:, input_length:]
        decoded_responses = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

    except Exception as e:
        traceback.print_exc()
        print(f"在阶段 {stage} 的文本生成过程中发生错误。错误信息：{e}")
        error_msg = traceback.format_exc()
        decoded_responses = "Error: " + error_msg

    return decoded_responses


def agentic_run_batch(stage, messages, processor, model, patient, dyn_mem=None, img_is_valid=False, self_reflection=False, use_llmfac=False):
    # batch 处理下 response 是一个列表。
    # 注意这里必须用 deepcopy，否则列表的多个 message 会指向同一个对象，导致任意修改都等于同时修改列表的全部内容。
    batch_messages = [copy.deepcopy(messages) for _ in range(len(patient))]
    stage_idx = int(re.findall(r'\d+', stage)[0])
    marked = 0

    if img_is_valid:
        response = get_visual_batch(batch_messages, processor, model, patient, use_llmfac)
    else:
        for i in range(len(patient)):
            batch_messages[i][-1]['content'] += ("患者信息如下：\n" + patient[i]['info'] + "\n" + dyn_mem[i])
            if patient[i]['id'] == "patient_323739": 
                for _ in range(5): print(dyn_mem[i], "   ===", i) 
                marked = i
            if stage_idx == patient[i]['reflection']['ref_stage']:
                batch_messages[i][-1]['content'] += ("额外建议如下：\n" + patient[i]['reflection']['ref_message'])  # 将 reflection 加入到当前 stage 的推理

        response = generate_text_batch(stage, batch_messages, processor.tokenizer, model, use_llmfac=use_llmfac)
        for _ in range(1):
            print('messages')
            print(batch_messages[marked])
            print('response')
            print(response[marked])
        if self_reflection:
            response_ref = []
            for i in range(len(patient)):
                try:
                    if "```" in response[i]:
                        tmp = re.search(r"```(.*?)```", response[i], re.DOTALL).group(1)
                        r = json.loads(tmp.replace('json',"", 1).strip())
                    else:
                        r = json.loads(response[i].replace('json',"", 1).strip())
                    if r["局部校验"]["症状判断"]["是否自洽"] == "否":
                        patient[i]['stage'] = 1
                        patient[i]['reflection'] = {"ref_stage": 1, "ref_message": r["局部校验"]["症状判断"]["修改建议"]}
                    elif r["局部校验"]["辨证结果"]["是否自洽"] == "否":
                        patient[i]['stage'] = 2
                        patient[i]['reflection'] = {"ref_stage": 2, "ref_message": r["局部校验"]["辨证结果"]["修改建议"]}
                    elif r["局部校验"]["治疗原则"]["是否自洽"] == "否":
                        patient[i]['stage'] = 3
                        patient[i]['reflection'] = {"ref_stage": 3, "ref_message": r["局部校验"]["治疗原则"]["修改建议"]}
                    elif r["局部校验"]["治疗基础方推荐"]["是否自洽"] == "否":
                        patient[i]['stage'] = 4
                        patient[i]['reflection'] = {"ref_stage": 4, "ref_message": r["局部校验"]["治疗基础方推荐"]["修改建议"]}
                    else:
                        patient[i]['stage'] = 6
                        patient[i]['reflection'] = {"ref_stage": 6, "ref_message": ""}
                except Exception as e:
                    patient[i]['stage'] = 7
                    patient[i]['reflection'] = {"ref_stage": 7, "ref_message": ""}  # 出现错误后当前样本直接跳过 reflection。
                    r = patient[i]['id'] + "   self-reflection error: json 对象解析失败。原始输出：" + response[i]
                    print(response[i])
                response_ref.append(r)


    memo_status = [memory_management(stage, batch_messages[i], patient[i], response[i] if not self_reflection else response_ref[i]) for i in range(len(patient))]
    for _ in range(1): 
        print('dy: ', DYNAMIC_MEMORY['patient_323739'][-1]['s3-caipan']['core_memory'])
        print('res: ', DYNAMIC_MEMORY['patient_323739'][-1]['s4-medicine']['prompt'])
    
    err_msg = ""
    for status in memo_status: 
        if 'Error' in status: err_msg += status + '\n======================\n'

    if err_msg == "": return 'SUCCESS'
    return err_msg