import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ['HF_HOME'] = './'
os.environ["DISABLE_FLASH_ATTENTION"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from RAGAgent import RAG_Module,safe_plan_RAG,check_plan_RAG,check_plan_system
from tools.models.utils import set_seed,append_result_to_csv,clear_cuda_cache,analyze_with_retry,create_custom_logger,dig_params,dataset_map,configd
from fastmcp.client.sampling import RequestContext
from mcp.types import CreateMessageResult, TextContent
from fastmcp.exceptions import ToolError
from fastmcp import Client
from tools.models.base import BaseAgent
import pandas as pd
import json
import asyncio
import time
class CardicAgent(BaseAgent):
    async def analyze(self, system_message: str, user_message: str):
        result = self.call_llm(system_message = system_message,user_message=user_message)
        return str(result)
doctor = CardicAgent("CardiacAI", "Decision", "InfeDeepSeekLLM")
rag = RAG_Module(doctor)

async def sampling_handler(ctx: RequestContext,system_message, user_message) -> CreateMessageResult:
    text = await doctor.analyze(system_message, user_message)
    return CreateMessageResult(content=TextContent(type="text", text=text), model="local-ai",role="assistant")

async def process_single_case(client,tools,tools_all, plan_result,logger, dfparams):
    case_start_time = time.time()        
    # step1: get whole plan and tools to use (whole plan)
    all_steps = [step['step'] for step in plan_result]

    # step2: run each step in the plan
    for i in range(len(plan_result)):
        plan_step = plan_result[i]
        tools_names = plan_step['tools_names']
        stepDp_ = plan_step['step']
        
        # step3: if more than one tool in one step
        if isinstance(tools_names, str):
            tools_names = [s.strip() for s in tools_names.split(",")]
        for tool_name in tools_names:
            logger.info(f"**** Step {i+1}: {stepDp_} ****")

            tool = next((t for t in tools if t.name == tool_name), None)
            schema = tool.inputSchema
            required_keys = schema.get("required", [])
            filtered_params = {k: dfparams[k] for k in required_keys if k in dfparams}
            if 'stepDp' in  filtered_params:
                filtered_params['stepDp'] = f"Step: using tool {tool_name} to perform: {stepDp_}"    
            try:        
                await asyncio.wait_for(client.call_tool(tool_name, filtered_params),timeout=500)
            except asyncio.TimeoutError:
                print(f"Tool {tool_name} timed out.")
                continue  
            except ToolError as e:
                print(f"Tool {tool_name} failed with ToolError: {e}")
                continue  
            await asyncio.sleep(3)

        # step4: stop or continue or change the plan   
        next_planned_step = all_steps[i+1] if i+1 < len(all_steps) else "No more planned steps"
        system_prompt = check_plan_system(dfparams["task_name"], next_planned_step, tools_all)
        
        log_path = os.path.join(dfparams['loggerPath'], str(dfparams['filename'])+'.log')
        with open(log_path, "r", encoding="utf-8") as f:
            logs = f.read()
        logs = f"Please review information below and assess whether the current evidence is sufficient to provide a final decision for {dfparams['task_name']}?\n" + logs  
        logs += (
                f"Return one valid JSON object with the following keys: "
                f'"conclusion" (think step by step internally before giving your final one or two sentence conclusion), '
                f'"answer" (a value between 0 and 1), '
                f'"action" ("stop" or "continue"),\n'
                f'"next_step": If "action" is "continue", then:\n'
                f'    - If continuing **with the original planned next step {next_planned_step}**, set "next_step" to **null**.\n'
                f'    - If proposing a new step or choosing a different step, provide it as a valid JSON object.\n'
                "Return 'stop' only if you are absolutely certain that the conclusion is final, definitive, and no further analysis or data is required.\n"
                "IMPORTANT: Only use information explicitly provided in the input. If a parameter or test result is not mentioned, do NOT assume or create it.\n")
        response,temp = check_plan_RAG(rag= rag, query_text=logs,system_prompt=system_prompt, max_attempts=5)
        temp_dict = json.loads(temp)
        logger.info(f"**** Step summary: conclusion: {temp_dict['conclusion']}; Current predicted score: {temp_dict['answer']}\n\n")

        
        # if stop
        if response.get("action") == "stop":
            break
        # if continue
        elif response.get("next_step") is not None:
            next_step = response["next_step"]

            if isinstance(next_step, str):
                next_step = {"step": next_step, "tools_names": tools_names}
            elif isinstance(next_step, dict):
                if "step" not in next_step or "tools_names" not in next_step:
                    raise ValueError("Invalid 'next_step' format. It must include 'step' and 'tools_names'.")
            else:
                raise ValueError("Invalid 'next_step' format. It must be a string or a dict.")
            next_step_desc = next_step['step']
            next_tools_list = next_step['tools_names']
            # if a new step: 
            # 1.delete the repeated step 
            plan_result = [
                s for s in plan_result
                if not (sorted(s['tools_names']) == sorted(next_tools_list))  
            ]
            # 2.append to the new plan/step
            plan_result.insert(i+1, {
                                'step': next_step_desc,
                                'tools_names': next_tools_list})
        else:
            continue
        
    # # step 5: summary
    decision_system_message = """You are the final decision maker. """
    with open(log_path, "r", encoding="utf-8") as f:
        logs = f.read()
    logs = (f"\n**** Question: Please analyze all the information below carefully, and provide your final decision and score for {dfparams['task_name']}. ****\n"+ logs)
    logs += (
            "Format your output EXACTLY as follows:\n"
            "{\"conclusion\": \"final two- to three-sentence summary\", \"score\": 0.72}\n"
            "Notes:\n"
            "- \"score\" must be a float between 0.0 and 1.0.\n"
            "- A score > 0.5 indicates a positive result (condition present).\n"
            "- A score < 0.5 indicates a negative result (condition absent).\n"
            "Return ONLY a valid JSON object with no nested JSON, arrays, markdown or explanatory text.\n"
            "IMPORTANT: Only use information explicitly provided in the input. Do NOT assume or fabricate any parameter or test result that is not mentioned.\n\n"
            
            "Internal Reasoning Instructions (do not include in output):\n"
            "1. Review each step and its predicted score to ensure data and conclusions are reasonable.\n"
            "2. Integrate all data into an independent, balanced conclusion without fabricating any information.\n\n"
        )
    rag_result = await analyze_with_retry(doctor, system_message=decision_system_message, user_message=logs, max_attempts=5, timeout=500, default_result=None)
    await asyncio.sleep(1)
    logger.info(f"**** {rag_result} ****")
    
    # step 6: boss check
    decision_system_message = """You are the final decision maker. """
    with open(log_path, "r", encoding="utf-8") as f:
        logs = f.read()
    logs = (f"\n**** Question: Do you fully agree with the conclusions and predicted score below for {dfparams['task_name']}? Please provide your final decision and score. ****\n" + logs)
    logs += (
        "Re-analyze all the above information carefully. Think step by step internally, critically evaluate the previous conclusions, and identify any potential assumptions or hallucinations. Then provide your final decision.\n"
        "Format your output EXACTLY as follows:\n"
        "{\"conclusion\": \"final two- to three-sentence summary\", \"score\": 0.72}\n"
        "Notes:\n"
            "- \"score\" must be a float between 0.0 and 1.0.\n"
            "- A score > 0.5 indicates a positive result (condition present).\n"
            "- A score < 0.5 indicates a negative result (condition absent).\n"
        "Return ONLY a valid JSON object with no nested JSON, arrays, markdown or explanatory text.\n"
        "IMPORTANT: Only use information explicitly provided in the input. Do NOT assume or fabricate any parameter or test result that is not mentioned.\n\n"
        
        "Internal Reasoning Instructions (do not include in output):\n"
        "1. Review each step and its predicted score to ensure data and conclusions are reasonable.\n"
        "2. Integrate all data into an independent, balanced conclusion without fabricating any information.\n\n")

    boss_result = await analyze_with_retry(doctor, system_message=decision_system_message, user_message=logs, max_attempts=5, timeout=500, default_result=None)
    await asyncio.sleep(1)
    logger.info(f"**** {boss_result} ****")

    case_end_time = time.time()
    case_duration = case_end_time - case_start_time
    logger.info(f"**** total_duration: {case_duration} ****")
    append_result_to_csv(dfparams['filename'], dfparams['label'],rag_result, boss_result,csv_path=dfparams['Result_dir'],csv=dfparams['savename']+'.csv')
    return
    

async def main():
    set_seed(0)
    async with Client("./Server.py", sampling_handler=sampling_handler) as client:
        # step1.check complex:
        system_message = ("You are the most authoritative cardiology expert. Your role is to determine the ComplexityLevel of the given cardiac-related task.")
        
        query_context = f"Task:\n{configd['task_name']}\n"
        user_message = (
                f"Given the following medical task, determine its complexity level. "
                f"Assume it is a typical presentation unless otherwise specified.\n\n"
                f"{query_context}\n"
                f"Complexity Guidelines:\n"
                f"1) basic: task has a clear diagnostic pipeline.\n"
                f"2) advanced: the task is complex and case-dependent or requires expert judgment beyond standard diagnostic criteria.\n\n"
                f"Respond with a JSON object containing a 'complexity' field with one of these values: 'basic' or 'advanced'.")

        response = await doctor.analyze(system_message=system_message, user_message=user_message)
        try:
            response_json = json.loads(response)
        except json.JSONDecodeError as e:
            print("JSON decode error:", e)
            response_json = {}
        complexity = response_json.get('complexity', 'basic')  
        
        # get all tools
        tools = await client.list_tools()
        tools_all = ", ".join(tool.name for tool in tools)
        tools_info = ""
        for tool in tools:
            tools_info += f"Name: {tool.name} ; Description: {tool.description}\n\n"
            
       # step2. run all steps or each
        if complexity != 'basic':
            datapath = "./MIMIC_IV.csv"
            df = pd.read_csv(datapath)
            for index in range(len(df)):
                clear_cuda_cache()
                row = df.iloc[index]
                dfparams = dig_params(row,datapath)
                dfparams.update(configd)
                
                logger = create_custom_logger(name=dfparams['loggerPath'], log_filename=str(dfparams['filename'])+'.log')
                query_text = f'''\
                            ***Task: {dfparams["task_name"]}***
                            ***Available data modalities: {dataset_map[dfparams["dataset"]]}***
                            
                            Available Resources/Tools:
                            {tools_info}
                            Please provide the whole plan for {dfparams["task_name"]}, indicating which tool to use at each step. 
                            Make sure the tools listed under "Available Resources/Tools": {tools_all}.
                            ''' 
                logger.info(f"**** Task: {dfparams['task_name']}. ****")
                logger.info(f"**** Dataset: {dataset_map[dfparams['dataset']]} ****")
                
                # # get whole plan
                plan_result = safe_plan_RAG(rag=rag, query_text=query_text, max_attempts=5)
                try:
                    await asyncio.wait_for(process_single_case(client, tools,tools_all, plan_result,logger, dfparams),timeout=500)
                except asyncio.TimeoutError:
                    print(f"timeout")
                await asyncio.sleep(1)
        
if __name__ == "__main__":
    asyncio.run(main())