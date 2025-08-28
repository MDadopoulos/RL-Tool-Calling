import re, json
from typing import Tuple, List, Dict
from collections import Counter

THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


def validate_result(result, answer):

    if len(result) == 0 or len(answer) == 0:
        if len(result) == len(answer):
            return 2
        else:
            return 0
    else:
        try:
            counter1_full = Counter((item["name"], json.dumps(item["arguments"], sort_keys=True)) 
                                    for item in result)
            counter2_full = Counter((item["name"], json.dumps(item["arguments"], sort_keys=True)) 
                                    for item in answer)
        except TypeError:
            return 0
        if counter1_full == counter2_full:
            return 2
        
        counter1_name = Counter(item["name"] for item in result)
        counter2_name = Counter(item["name"] for item in answer)

        if counter1_name == counter2_name:
            return 1
        
        return 0

def validate_format(tool_call_list):
    for item in tool_call_list:
        if not isinstance(item, dict):
            return False
    for item in tool_call_list:
        if "name" not in item.keys() or "arguments" not in item.keys():
            return False
    return True

def extract_solution(tool_call_str):
    
    marker = "<|im_start|>assistant"
    index = tool_call_str.rfind(marker)
    if index != -1:
        tool_call_str = tool_call_str[index:]
        
    output_string = tool_call_str

    pattern = r'<tool_call>(.*?)</tool_call>'
    matches = list(re.finditer(pattern, tool_call_str, flags=re.DOTALL))
    if not matches:
        return None, False, output_string
    last_content = matches[-1].group(1).strip()
    try:
        return json.loads(last_content), True, output_string
    except json.JSONDecodeError:
        return None, True, output_string


def diagnose(output_text: str, gt_calls: str) -> Dict[str, float]:
    """Return a dict of booleans-as-floats for logging/debugging."""
    
    answer = json.loads(gt_calls) 
    result, has_call_block, output_string = extract_solution(output_text)
    has_think = bool(THINK_RE.search(output_string))

    valid_format = False
    name_match = False
    args_match = False
    fully_correct = False

    if isinstance(result, str):
        try:
            result = json.loads(result)
        except json.JSONDecodeError:
            result = None
    if isinstance(result, dict):
        tem = []
        tem.append(result)
        result = tem
    if isinstance(answer, str):
        answer = json.loads(answer)
    
    if has_call_block and isinstance(result, list):
        valid_format = validate_format(result)
        if valid_format:
            res = validate_result(result, answer)
            if res == 2:
                fully_correct = True
                name_match = True
                args_match = True
            elif res == 1:
                name_match = True
                args_match = False
            else:
                name_match = False
                args_match = False

    return {
        "has_think": has_think,
        "has_call_block": has_call_block,
        "valid_format": valid_format,
        "name_match": name_match,
        "args_match": args_match,
        "fully_correct": fully_correct,
    }

def toolcall_reward(output_text: str, gt_calls: str) -> Tuple[float,Dict[str, float]]:
    
    d = diagnose(output_text, gt_calls)
    total = 0.0
    if d["has_think"]:
        total += 0.2

    if d["fully_correct"]:
        total += 0.8
    else:
        if d["valid_format"]:
            total += 0.2
        if d["name_match"]:
            total += 0.2
   
    return total,d

