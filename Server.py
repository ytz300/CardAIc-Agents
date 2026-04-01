# cache is used to store the results of each tool, so that the same tool does not need to be run multiple times for the same patient.
import os
import torch
from tools import LabTechnician,ECGTechnician,EchoTechnician,Electrophysiologists,EchoSegmenter,CardiologyFellow,MultiDiscussion
from tools.models.utils import create_custom_logger
from fastmcp import FastMCP
mcp = FastMCP(name="CardiacAI Server")

def get_cache_path(tool_name: str, filename: int, index: int = None):
    CACHE_DIR = "./1Dignose"
    patient_dir = os.path.join(CACHE_DIR, str(filename),'cache')
    os.makedirs(patient_dir, exist_ok=True)
    if index is None:
        file_name = f"{tool_name}.pt"
    else:
        file_name = f"{tool_name}_{index}.pt"
    return os.path.join(patient_dir, file_name)

async def summarize_tool_result(tool_name: str, savename: str, loggerPath: str,result):
    logger = create_custom_logger(name=loggerPath, log_filename=str(savename) +".log")
    logger.info(f"Tool *{tool_name}* returned:\n {result}")

@mcp.tool(
    name="textProcessor",
    description="This tool preprocesses laboratory test results for downstream analysis by extracting clinical information such as demographics, lab results, and medication history from structured or semi-structured text. It does not process imaging data or evaluate image outputs.")
async def textProcessor(filename: int, datapath: str, promptcase: str,loggerPath: str):
    cache_path_0 = get_cache_path(tool_name="textProcessor", filename=filename, index=0)
    cache_path_1 = get_cache_path(tool_name="textProcessor", filename=filename, index=1)
    if not os.path.exists(cache_path_0):
        result = LabTechnician.text_process(filename, datapath, promptcase)
        torch.save(result[0], cache_path_0)
        torch.save(result[1], cache_path_1)
        await summarize_tool_result(tool_name="textProcessor", savename=filename,loggerPath=loggerPath, result=result[1])
    else:
        result = torch.load(cache_path_1, weights_only=False)
        await summarize_tool_result(tool_name="textProcessor", savename=filename,loggerPath=loggerPath, result=result)

        
@mcp.tool(
    name="ecgProcessor",
    description="This tool preprocesses raw 12-lead ECG signals and extracts quantitative parameters to support downstream ECG analysis, such as the mean amplitude and standard deviation for each lead.")
async def ecgProcessor(filename:int, ecgpath: str,loggerPath: str):
    cache_path_0 = get_cache_path(tool_name="ecgProcessor", filename=filename, index=0)
    cache_path_1 = get_cache_path(tool_name="ecgProcessor", filename=filename, index=1)
    if not os.path.exists(cache_path_0):
        result =  ECGTechnician.ecg_process(ecgpath)
        torch.save(result[0], cache_path_0)
        torch.save(result[1], cache_path_1)
        await summarize_tool_result(tool_name="ecgProcessor", savename=filename, loggerPath=loggerPath,result=result[1])
        
    else:
        result = torch.load(cache_path_1, weights_only=False)
        await summarize_tool_result(tool_name="ecgProcessor", savename=filename,loggerPath=loggerPath, result=result)
        

@mcp.tool(
    name="ecgPeremater",
    description="This tool extracts important clinical parameters from 12-lead ECG to further improve cardiac-related analysis, where extracted parameters include signal quality scores, heart rate variability (HRV) features, wave durations (e.g., QRS, PR, QT intervals).")
async def ecgPeremater(filename:int,ecgpath: str, save_beats: str,loggerPath: str):
    cache_path_0 = get_cache_path(tool_name="ecgPeremater", filename=filename, index=None)
    if not os.path.exists(cache_path_0):
        result =  Electrophysiologists.ECGPeremater(ecgpath, save_beats)
        torch.save(result, cache_path_0)
        await summarize_tool_result(tool_name="ecgPeremater", savename=filename, loggerPath=loggerPath,result=result)
    else:
        result = torch.load(cache_path_0, weights_only=False)
        await summarize_tool_result(tool_name="ecgPeremater", savename=filename, loggerPath=loggerPath,result=result)

@mcp.tool(
    name="echoProcessor",
    description="This tool functions as an echocardiogram view classifier by processing raw DICOM data to extract specific standard cardiac views—including apical (A2C, A3C, A4C, A5C), parasternal, suprasternal, subcostal, and Doppler views—and also serves as preprocessing to support downstream echocardiogram analysis.")
async def echoProcessor(filename: int, save_view_path: str, video_path: str, image_path: str, echopath: str):
    cache_path_0 = get_cache_path(tool_name="echoProcessor", filename=filename, index=0)
    cache_path_1 = get_cache_path(tool_name="echoProcessor", filename=filename, index=1)
    if not os.path.exists(cache_path_0):
        result =  EchoTechnician.echo_process(filename, save_view_path, video_path, image_path, echopath)
        torch.save(result[0], cache_path_0)
        torch.save(result[1], cache_path_1)


@mcp.tool(
    name="echoSeg",
    description="This tool assesses cardiac function by segmenting the left ventricle (LV) in apical four-chamber (A4C) echocardiograms. The resulting contours across the cardiac cycle can be analyzed by downstream tools to calculate key cardiac parameters.")
async def EchoSegF(filename: int, save_view_path: str, video_path: str, image_path: str, echopath: str, save_seg: str, save_beats: str):
    if os.path.exists(save_seg) and not os.listdir(save_seg):
        cache_path_0 = get_cache_path(tool_name="echoProcessor", filename=filename, index=0)
        cache_path_1 = get_cache_path(tool_name="echoProcessor", filename=filename, index=1)
        if not os.path.exists(cache_path_0):
            result =  EchoTechnician.echo_process(filename, save_view_path, video_path, image_path, echopath)
            torch.save(result[0], cache_path_0)
            torch.save(result[1], cache_path_1)
            echoProcessor_0 = result[0]
        else:
            echoProcessor_0 = torch.load(cache_path_0, weights_only=False)
        EchoSegmenter.EchoSeg(echoProcessor_0, save_seg, save_beats)


@mcp.tool(
    name="HFLabEcgEchoExpert",
    description="A heart failure (HF) diagnosis tool based on fine-tuned model to directly output result from preprocessed clinical laboratory tests, ECG, and echocardiogram data.")
async def HFLabEcgEchoExpert(filename: int, Leemodel_paths: list, datapath: str,loggerPath: str,promptcase: str,save_view_path, video_path, image_path, echopath,ecgpath):
    cache_path_00 = get_cache_path(tool_name="HFLabEcgEchoExpert", filename=filename, index=0)
    if not os.path.exists(cache_path_00):
        # text processing
        cache_path_0 = get_cache_path(tool_name="textProcessor", filename=filename, index=0)
        cache_path_1 = get_cache_path(tool_name="textProcessor", filename=filename, index=1)
        if not os.path.exists(cache_path_0):
            result = LabTechnician.text_process(filename, datapath, promptcase)
            torch.save(result[0], cache_path_0)
            torch.save(result[1], cache_path_1)
            textProcessor = result[0] # tensor
        else:
            textProcessor = torch.load(cache_path_0, weights_only=False)
        
        # echo processing: view, tensor,
        cache_path_0 = get_cache_path(tool_name="echoProcessor", filename=filename, index=0)
        cache_path_1 = get_cache_path(tool_name="echoProcessor", filename=filename, index=1)
        if not os.path.exists(cache_path_0):
            result = EchoTechnician.echo_process(filename, save_view_path, video_path, image_path, echopath)
            torch.save(result[0], cache_path_0)
            torch.save(result[1], cache_path_1)
            echoProcessor = result[0] # tensor
        else:
            echoProcessor = torch.load(cache_path_0, weights_only=False)
        
        cache_path_0 = get_cache_path(tool_name="ecgProcessor", filename=filename, index=0)
        cache_path_1 = get_cache_path(tool_name="ecgProcessor", filename=filename, index=1)
        if not os.path.exists(cache_path_0):
            result = ECGTechnician.ecg_process(ecgpath)
            
            torch.save(result[0], cache_path_0)
            torch.save(result[1], cache_path_1)
            ecgProcessor =  result[0] # tensor
        else:
            ecgProcessor = torch.load(cache_path_0, weights_only=False)

        result =  CardiologyFellow.TGMM_agent(Leemodel_paths, textProcessor, ecgProcessor, echoProcessor, datapath)
        torch.save(result, cache_path_00)
        await summarize_tool_result(tool_name="HFLabEcgEchoExpert", savename=filename,loggerPath=loggerPath, result=result)
    else:
        result = torch.load(cache_path_00, weights_only=False)
        await summarize_tool_result(tool_name="HFLabEcgEchoExpert", savename=filename,loggerPath=loggerPath, result=result)   

@mcp.tool(
    name="LabEcgEcho_CardiacAI_Team",
    description="This tool aims to further improve the accuracy of clinical conclusions in cardiac-related tasks by facilitating multidisciplinary discussion."
)
async def LabEcgEcho_CardiacAI_Team(task_name: str,label: int,save_seg,image_path,video_path,save_beats,model_key,doctor_model_key,
                                    logs_dir,filename, datapath, promptcase,save_view_path, echopath,ecgpath,Leemodel_paths,loggerPath):

    cache_path_0 = get_cache_path(tool_name="textProcessor", filename=filename, index=0)
    cache_path_1 = get_cache_path(tool_name="textProcessor", filename=filename, index=1)
    if not os.path.exists(cache_path_0):
        result = LabTechnician.text_process(filename, datapath, promptcase)
        torch.save(result[0], cache_path_0)
        torch.save(result[1], cache_path_1)
        textProcessor_0 = result[0] # tensor
        textProcessor_1 = result[1] # descrioption
    else:
        textProcessor_0 = torch.load(cache_path_0, weights_only=False)
        textProcessor_1 = torch.load(cache_path_1, weights_only=False)
    
    # echo processing: view, tensor,
    cache_path_0 = get_cache_path(tool_name="echoProcessor", filename=filename, index=0)
    cache_path_1 = get_cache_path(tool_name="echoProcessor", filename=filename, index=1)
    if not os.path.exists(cache_path_0):
        result = EchoTechnician.echo_process(filename, save_view_path, video_path, image_path, echopath)
        torch.save(result[0], cache_path_0)
        torch.save(result[1], cache_path_1)
        echoProcessor_0 = result[0] # tensor
        echoProcessor_1 = result[1] # view list
    else:
        echoProcessor_0 = torch.load(cache_path_0, weights_only=False)
        echoProcessor_1 = torch.load(cache_path_1, weights_only=False)

    # echo segmentation
    size_folder = os.path.join(save_seg, "size")
    if os.path.exists(size_folder) and not os.listdir(size_folder):
        EchoSegmenter.EchoSeg(echoProcessor_0, save_seg, save_beats)
    
    
    # ecg processing
    cache_path_0 = get_cache_path(tool_name="ecgProcessor", filename=filename, index=0)
    cache_path_1 = get_cache_path(tool_name="ecgProcessor", filename=filename, index=1)
    if not os.path.exists(cache_path_0):
        result = ECGTechnician.ecg_process(ecgpath)
        torch.save(result[0], cache_path_0)
        torch.save(result[1], cache_path_1)
        ecgProcessor_0 =  result[0] # tensor
        ecgProcessor_1 =  result[1] # perematers
    else:
        ecgProcessor_0 = torch.load(cache_path_0, weights_only=False)
        ecgProcessor_1 = torch.load(cache_path_1, weights_only=False)
    
    # ecg peremater
    cache_path_0 = get_cache_path(tool_name="ecgPeremater", filename=filename, index=None)
    if not os.path.exists(cache_path_0):
        ecgPeremater = Electrophysiologists.ECGPeremater(ecgpath, save_beats)
        torch.save(ecgPeremater, cache_path_0)
    else:
        ecgPeremater =  torch.load(cache_path_0, weights_only=False)
    
    # expertis
    cache_path_00 = get_cache_path(tool_name="HFLabEcgEchoExpert", filename=filename, index=0)
    if not os.path.exists(cache_path_00):
        HFLabEcgEchoExpert= CardiologyFellow.TGMM_agent(Leemodel_paths, textProcessor_0, ecgProcessor_0, echoProcessor_0, datapath)
        torch.save(HFLabEcgEchoExpert, cache_path_00)
    else:
        HFLabEcgEchoExpert= torch.load(cache_path_00, weights_only=False)

    cache_path = get_cache_path(tool_name="LabEcgEcho_CardiacAI_Team", filename=filename, index=0)
    if not os.path.exists(cache_path):
        result = MultiDiscussion(
                            task_name=task_name,
                            filename=filename,
                            label=label,
                            textProcessor_1=textProcessor_1,
                            echoProcessor_1=echoProcessor_1,
                            ecgPeremater=ecgPeremater,
                            ecgProcessor_1=ecgProcessor_1,
                            save_seg=save_seg,
                            HFLabEcgEchoExpert=HFLabEcgEchoExpert,
                            image_path=image_path,
                            video_path=video_path,
                            save_beats=save_beats,
                            model_key=model_key,
                            doctor_model_key=doctor_model_key,
                            logs_dir=logs_dir)
        torch.save(result, cache_path)
        await summarize_tool_result(tool_name="LabEcgEcho_CardiacAI_Team", savename=filename, loggerPath=loggerPath,result=result)
    else:
        result= torch.load(cache_path, weights_only=False)
        await summarize_tool_result(tool_name="LabEcgEcho_CardiacAI_Team", savename=filename, loggerPath=loggerPath,result=result)
if __name__ == "__main__":
    mcp.run()


