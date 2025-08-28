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

##from tooln-1 preprocess verl 
import os
from datasets import Dataset,load_from_disk


import json
import random

qwen_tool_prompts ="""# Tool

Here is a list of functions in JSON format that you can invoke:

<tools>
{tools}
</tools>

In each action step, you MUST: 
1. Think about the reasoning process in the mind and enclosed your reasoning within <think> </think> XML tags.
2. Then, provide a json object with function names and arguments within <tool_call></tool_call> XML tags. i.e., <tool_call>[{{"name": <function-name>, "arguments": <args-json-object>}}, {{"name": <function-name2>, "arguments": <args-json-object2>}}, ...]</tool_call>
3. Make sure both the reasoning and the tool call steps are included together in one single reply.
A complete reply example is: <think>To address the query, I need to send the email to Bob and then buy the banana through walmart. </think> <tool_call> [{{"name": "email", "arguments": {{"receiver": "Bob", "content": "I will bug banana through walmart"}}}}, {{"name": "walmart", "arguments": {{"input": "banana"}}}}]</tool_call>. Please make sure the type of the arguments is correct. 
"""

def dict2hg(data):
    hg_data = {"tools": [], "conversations": [], "answer": [], "raw_system": [], "id": []}
    for item in data:
        tool = json.dumps(item["tools"])
        hg_data["tools"].append(tool)
        hg_data["conversations"].append(item["conversations"])
        answer = json.dumps(item["answer"])
        hg_data["answer"].append(answer)
        hg_data["raw_system"].append(item["raw_system"])
        hg_data["id"].append(item.get("id", ""))
    hg_data= {"tools": hg_data["tools"][:], "conversations": hg_data["conversations"][:], "answer": hg_data["answer"][:], "raw_system": hg_data["raw_system"][:], "id": hg_data["id"][:]}
    hg_data = Dataset.from_dict(hg_data)
    return hg_data

def construct_prompt(dp):

    def format_tools(tools):
        tools = json.loads(tools)
        string = ""
        for tool in tools:
            string += json.dumps({"type": "function", "function": tool}) + "\n"
        if string[-1] == "\n":
            string = string[:-1]
        return string

    tools = format_tools(dp["tools"])
    tool_prompt = qwen_tool_prompts.format(tools = tools)
    system = dp["raw_system"]
    conversations = dp["conversations"]
    prompt = []
    prompt.append({"role": "system", "content": system + tool_prompt})
    for item in conversations:
        if item["from"] == "user" or item["from"] == "human":
            prompt.append({"role": "user", "content": item["value"]})
        elif item["from"] == "assistant" or item["from"] == "gpt":
            prompt.append({"role": "assistant", "content": item["value"]})
        elif item["from"] == "tool":
            prompt.append({"role": "tool", "content": item["value"]})
        elif item["from"] == "function_call":
            prompt.append({"role": "assistant", "content": json.dumps(item["value"])})
    return prompt

if __name__ == '__main__':

    import argparse
    parser = argparse.ArgumentParser(description="Preprocess raw data for tool calling.")
    parser.add_argument("--raw_data_path", type=str, default="data/raw/processed_all_raw_data.json", help="Path to the raw data JSON file")
    parser.add_argument("--output_dir", type=str, default="data/processed/toolcall_data", help="Directory to save the processed data")
    args = parser.parse_args()

    with open(args.raw_data_path , 'r', encoding='utf-8') as file:
        raw_dataset = json.load(file)
    
    
    dataset = dict2hg(raw_dataset)
    
    def process_fn(example, idx):
        data = {}
        data["prompt"] = construct_prompt(example)
        data["expected_calls"] = example["answer"]     # for reward
        data["tools_spec"] = example["tools"]   
        data["id"] = example["id"] 
        data["index"] = idx
        data["prompt_type"] = "qwen"

        return data

    dataset = dataset.map(function=process_fn, with_indices=True)

    

    # Save locally (folder will be created)
    dataset.save_to_disk(args.output_dir)

    #dataset.to_parquet(os.path.join("data/processed/toolcall_data", 'all_data.parquet'))

    # # Later: load it back (restores splits, features, column types)
    # restored = load_from_disk("data/processed/toolcall_data")

    # split the dataset
    #new_dataset = dataset.train_test_split(test_size=0.01, seed=42)

    # train_dataset = new_dataset["train"],
    # test_dataset = new_dataset["test"],
    # train_dataset.to_parquet(os.path.join("data/processed/toolcall_data", 'train.parquet'))
    # test_dataset.to_parquet(os.path.join("data/processed/toolcall_data", 'test.parquet'))

    