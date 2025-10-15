# Copyright 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

# Modifications:
# - Modified by: Michail Dadopoulos (2025)
# - Source: https://github.com/NVlabs/Tool-N1/blob/f9b48492c7894dcdfeb0431def8bda24249a4e9c/data_process/raw_data_process.py 

import json
import re
from datasets import load_dataset
import os
import random
from tqdm import tqdm
from ..utils.tool_utils import parse_function_string, extract_functions_from_system, validate_function_format
import random
import copy

DEFAULT_PROMPT = """You are an expert in composing functions. You are given a question and a set of possible functions. \nBased on the question, you will need to make one or more function/tool calls to achieve the purpose. \nIf none of the function can be used, point it out. If the given question lacks the parameters required by the function,\nalso point it out. You should only return the function call in tools call sections. Here is a list of functions in JSON format that you can invoke:
"""

def _preprocess_toolace(data, include_nocall=False):

    filtered = []
    for d in data:
        tools = extract_functions_from_system(d["system"])
        if not tools:
            continue
        item = {"tools": json.dumps(tools)}
        marker = "Here is a list of functions in JSON format that you can invoke:\n"
        idx = d["system"].find(marker)
        item["system"] = d["system"][: idx + len(marker)]
        convs = []
        for c in d["conversations"]:
            if (c["from"] == "gpt" or c["from"] == "assistant") and c["value"].startswith("[") and c["value"].endswith("]"):
                funcs = parse_function_string(c["value"])
                if funcs and validate_function_format(c["value"]):
                    c["from"] = "function_call"
                    c["value"] = json.dumps([{"name": f[0], "arguments": f[1]} for f in funcs])
            convs.append(c)
        item["conversations"] = convs
        filtered.append(item)

    results = []
    for d in filtered:
        cs, sys, tools = d["conversations"], d["system"], d["tools"]
        # for i, c in enumerate(cs):
        #     if c["from"] == "function_call" and c["value"].startswith("[") and c["value"].endswith("]"):
        #         results.append({"system": sys, "conversations": cs[:i], "answer": json.loads(c["value"]), "tools": tools})
        #     if (c["from"] == "gpt" or c["from"] == "assistant") and include_nocall:
        #         results.append({"system": sys, "conversations": cs[:i], "answer": [], "tools": tools})
        
        i = 0
        while i < len(cs):
            msg = cs[i]
            if msg["from"] == "function_call" and c["value"].startswith("[") and c["value"].endswith("]"):
                start = i
                calls = []
                j=i
                while j < len(cs) and cs[j]["from"] in {"function_call", "tool"}:
                    if cs[j]["from"] == "function_call" and cs[j]["value"].startswith("[") and cs[j]["value"].endswith("]"):
                        calls.extend(json.loads(cs[j]["value"]))
                    j += 1
                results.append({"system": sys, "conversations": cs[:start], "answer": calls, "tools": tools})
                i = j
            else:
                i += 1
    results = [r for r in results if r["tools"]]
    final = []
    for r in results:
        if len(r["conversations"]) >=2:
            id = "toolace_multiple_turn"
        else:
            id = "toolace_single_turn"
        out = {
            "raw_system": r["system"],
            "tools": json.loads(r["tools"]),
            "conversations": r["conversations"],
            "answer": r["answer"],
            "id": id
        }
        for c in out["conversations"]:
            if c["from"] == "function_call" and c["value"].startswith("[") and c["value"].endswith("]"):
                c["from"] = "function_call"
        final.append(out)

    return [
        f for f in final
        if all(ans["name"] in {tool["name"] for tool in f["tools"]} for ans in f["answer"])
    ]


def _preprocess_xlam(origin_data):

    processed_data = []
    tools = origin_data["tools"]
    answers = origin_data["answers"]
    queries = origin_data["query"]
    length = len(origin_data["id"])
    print("length", length)
    for tem in range(length):
        processed_tem = {}
        processed_tem["tools"] = tools[tem]
        processed_tem["conversations"] = []
        processed_tem["conversations"].append({"from": "human", "value": queries[tem]})
        functions = json.loads(answers[tem])
        for fun in functions:
            processed_tem["conversations"].append({"from": "function_call", "value": json.dumps(fun)})
        processed_data.append(processed_tem)

    final_data = []
    for data in processed_data:
        data["tools"] = json.loads(data["tools"])
        conversation = {"from": "human", "value": data["conversations"][0]["value"]}
        answer = []
        for index, item in enumerate(data["conversations"]):
            if item["from"] == "function_call":
                answer.append(json.loads(item["value"]))
        data["answer"] = answer
        data["conversations"] = [conversation]
        data["raw_system"] = DEFAULT_PROMPT
        data["id"] = "xlam"
        final_data.append(data) 

    return final_data

def pre_process_raw_data(data_names, include_nocall=False):

    # toolace - single turn and multi turn
    if data_names == "toolace":
        dataset=load_dataset("Team-ACE/ToolACE", split="train", cache_dir="data/raw/toolace/")
        result = _preprocess_toolace(dataset, include_nocall=include_nocall)
    # xlam - single turn 
    elif data_names == "xlam":
        dataset = load_dataset("Salesforce/xlam-function-calling-60k", split="train", cache_dir="data/raw/xlam/")
        dataset_dict = dataset.to_dict()
        result = _preprocess_xlam(dataset_dict)
    else:
        raise ValueError(f"Error: The dataset '{data_names}' is not supported. Please check the dataset name or implement support for it.")
    
    return result

def pre_process_all_raw_data(output_dir="data/raw/"):

    data_sum = []

    toolace = pre_process_raw_data("toolace")
    print("toolace", len(toolace))

    data_sum.extend(toolace)

    xlam = pre_process_raw_data("xlam")
    print("xlam", len(xlam))
    data_sum.extend(xlam) 
    save_path = os.path.join(output_dir,"processed_all_raw_data.json")
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(data_sum, f, ensure_ascii=False, indent=4)
    print(f"Processed data saved to {save_path}")




if __name__ == "__main__":
    
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess all raw data.")
    parser.add_argument("--output_dir", type=str, default="data/raw/", help="Path to save processed data")
    args = parser.parse_args()
    pre_process_all_raw_data(args.output_dir)