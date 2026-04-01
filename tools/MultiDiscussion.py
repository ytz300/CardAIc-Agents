import os
import json
from typing import Dict, Any, List
import time
from tools.models.utils import save_json, preprocess_response_string,load_paths,set_seed,get_echo_ivpd
from tools.models.base import BaseAgent,AgentType,MedicalSpecialty

def generate_multiround_prompt(rounds_data):
    prompt = "This is a structured summary of the multidisciplinary AI team discussion.\n"
    prompt += f"Total rounds: {len(rounds_data)}.\n\n"

    for round_info in rounds_data:
        r = round_info.get('round', 'Unknown')
        prompt += f"---\nRound {r}:\n"

        prompt += "Specialists' opinions:\n"
        for i, op in enumerate(round_info.get('opinions', [])):
            doctor_id = op.get('doctor_id', f'doctor_{i+1}')
            specialty = op.get('specialty', 'Unknown Specialty')
            opinion = op.get('opinion', {})
            explanation = opinion.get('explanation', 'No explanation provided.')
            answer = opinion.get('answer', None)

            prompt += f"- {doctor_id} ({specialty}): {explanation}\n"
            if answer is not None:
                prompt += f"  -> Likelihood estimate: {float(answer)*100:.1f}%\n"

        synthesis1 = round_info.get('synthesis1', {}).get('explanation', 'No synthesis explanation provided.')
        prompt += f"Synthesis after opinions: {synthesis1}\n"

        reviews = round_info.get('reviews', [])
        if reviews:
            prompt += "Specialists' reviews:\n"
            for j, rev in enumerate(reviews):
                doctor_id = rev.get('doctor_id', f'doctor_{j+1}')
                specialty = rev.get('specialty', 'Unknown Specialty')
                review = rev.get('review', {})
                agree = review.get('agree', None)
                reason = review.get('reason', 'No reason provided.')
                answer = review.get('answer', None)

                agree_text = 'Agrees' if agree else 'Disagrees' if agree is not None else 'No clear agreement'
                prompt += f"- {doctor_id} ({specialty}): {agree_text}.\n"
                prompt += f"  Reason: {reason}\n"
                if answer is not None:
                    prompt += f"  -> Revised likelihood: {float(answer)*100:.1f}%\n"

        synthesis2 = round_info.get('synthesis2', {}).get('explanation', 'No final synthesis provided.')
        prompt += f"Final synthesis after reviews: {synthesis2}\n\n"
    return prompt

# avoid circular import
class Orchestrator(BaseAgent):
    def analyze(self, system_message: str, user_message: str,item=[]):
        result = self.call_llm(system_message = system_message, user_message=user_message, item=item)
        return result

# decide which specialty is best for analysis
class ExpertGathererAgent(BaseAgent):
    def __init__(self, orchestrator: Orchestrator):
        self.Orch = orchestrator
        self.agent_id = "expert_gatherer"
        
    def gather_ehr_domain_experts(self,question,task_type,item) -> List[MedicalSpecialty]:
        print(f"Expert gatherer {self.agent_id} identifying specialists for {task_type}")

        system_message = (
                        f"You are a medical coordinator who determines which medical specialists are best suited to analyze patient clinical data for {task_type}."
                        "Identify the two most relevant medical specialties and respond with a flat JSON object containing a 'fields' array."
                        "Example: {\"fields\": [\"Cardiology\", \"Critical Care Medicine\"]}. "
                        "Do not include explanations, thought process, nested structures, markdown, or repeated values."
                        "IMPORTANT: Please respond in English only. ")
        
        user_message = f"""
                        Identify the two most appropriate medical specialties to analyze the patterns for {task_type}.
                        You need review and refer the following information:
                        {question}
                        Return a strict JSON format like this:
                        {{"fields": ["Cardiology", "Critical Care Medicine"]}}
                        Do not include any explanation, thought process, or additional text.
                        """

        attempt = 0
        max_retries = 5
        while attempt < max_retries:
            attempt += 1
            try:
                response_text = self.Orch.analyze(system_message, user_message, item=item)
                result = json.loads(preprocess_response_string(response_text))
                specialties = result.get("fields", [])
                # Map to our specialty enum
                valid_specialties = []
                for spec in specialties:
                    spec_lower = spec.lower().strip()
                    if "critical" in spec_lower or "intensive" in spec_lower or "icu" in spec_lower:
                        valid_specialties.append(MedicalSpecialty.CRITICAL_CARE)
                    elif "cardio" in spec_lower or "heart" in spec_lower:
                        valid_specialties.append(MedicalSpecialty.CARDIOLOGY)
                    elif "pulmon" in spec_lower or "respiratory" in spec_lower or "lung" in spec_lower:
                        valid_specialties.append(MedicalSpecialty.PULMONOLOGY)
                    elif "infect" in spec_lower or "microbi" in spec_lower:
                        valid_specialties.append(MedicalSpecialty.INFECTIOUS_DISEASE)
                    elif "nephro" in spec_lower or "kidney" in spec_lower or "renal" in spec_lower:
                        valid_specialties.append(MedicalSpecialty.NEPHROLOGY)
                    elif "hemat" in spec_lower or "blood" in spec_lower:
                        valid_specialties.append(MedicalSpecialty.HEMATOLOGY)
                    elif "endocrin" in spec_lower or "metabol" in spec_lower or "diabet" in spec_lower:
                        valid_specialties.append(MedicalSpecialty.ENDOCRINOLOGY)
                    else:
                        valid_specialties.append(MedicalSpecialty.CRITICAL_CARE)

                # Remove duplicates while preserving order
                seen_specialties = set()
                valid_specialties = [s for s in valid_specialties if not (s in seen_specialties or seen_specialties.add(s))]

                # Ensure we have exactly 3 specialties
                if len(valid_specialties) < 2:
                    default_specialties = [
                        MedicalSpecialty.CRITICAL_CARE,
                        MedicalSpecialty.CARDIOLOGY,
                        MedicalSpecialty.PULMONOLOGY
                    ]
                    for specialty in default_specialties:
                        if specialty not in valid_specialties and len(valid_specialties) < 2:
                            valid_specialties.append(specialty)

                return valid_specialties[:2]  # Return exactly 3 specialties

            except json.JSONDecodeError:
                if attempt == max_retries:
                   return ['Cardiology', 'Critical Care Medicine'] # in case of failure, return default specialties
                else:
                    time.sleep(1)  # Exponential backoff


class DoctorAgent(BaseAgent):
    def __init__(self,
                 agent_id: str,
                 specialty: MedicalSpecialty,
                 model_key: str = "InfeMedGemmaVLM"):
        super().__init__(agent_id, AgentType.DOCTOR, model_key)
        self.specialty = specialty
        print(f"Initializing {specialty.value} doctor agent, ID: {agent_id}, Model: {model_key}")

    def analyze_dot(self, question: str, task_type: str,item=[],rPrevious=None) -> Dict[str, Any]:
        print(f"Doctor {self.agent_id} ({self.specialty.value}) analyzing data with model: {self.model_key}")
        system_message = (
                            f"You are a specialist in {self.specialty.value} with expertise in {task_type}. "
                            f"Focus on patterns and trends in the datasets that are relevant to your {self.specialty.value} expertise. "
                            "Your output should be in JSON format, including: "
                            "1. 'explanation': Analysis of the data from your specialty perspective (2-3 sentences, concise, avoid repetition). "
                            f"2. 'answer': A value between 0 and 1 representing the probability that the current evidence supports {task_type}, where a higher value means stronger support."
                            "IMPORTANT: Return ONLY a valid JSON object. It must NOT contain nested JSON, arrays, repeated phrases, or markdown. "
                            "IMPORTANT: Avoid using code snippets or function-style notation. "
                            "IMPORTANT: Please respond in English only. "
                            "Example format: {\"explanation\": \"Your analysis as a single string\", \"answer\": 0.75}"
                        )
        # add synthesis from previous round
        synthesis1_ = ("Note: Last round's decision from the raw data: " + (rPrevious.get('synthesis1') or {}).get('explanation', '')) if rPrevious else ''
        synthesis2_ = ("Note: Last round's decision after adding the output from the other tools: " + (rPrevious.get('synthesis2') or {}).get('explanation', '')) if rPrevious else ''
        user_message = (f"{question}\nAs a {self.specialty.value} specialist, analyze above information and return your result in strict JSON format with the fields: \"explanation\" and \"answer\". {synthesis1_}{synthesis2_}.")


        max_retries = 5
        attempt = 0
        while attempt < max_retries:
            attempt += 1
            try:
                # Call LLM with retry mechanism
                response_text = self.call_llm(system_message, user_message, item=item)
                # Parse response
                result = json.loads(preprocess_response_string(response_text))
                print(f"Doctor {self.agent_id} response successfully parsed")
                if 'answer' in result:
                    try:
                        answer_value = float(result['answer'])
                        result['answer'] = max(0.0, min(1.0, answer_value))
                    except (ValueError, TypeError):
                        print(f"Doctor {self.agent_id} provided invalid answer format, defaulting to 0.5")
                        result['answer'] = 0.5
                else:
                    result['answer'] = 0.5
                return result
            except json.JSONDecodeError:
                if attempt == max_retries:
                    result = {'answer': 0.5, 'explanation': f'Doctor {self.agent_id} response is not valid JSON after {max_retries} attempts.'}
                    return result
                else:
                    print(f"Attempt {attempt} failed to parse JSON, retrying...")
                    time.sleep(1)

    def review_synthesis(self, synthesis: Dict[str, Any], task_type: str,itemOther=[]) -> Dict[str, Any]:
        print(f"Doctor {self.agent_id} ({self.specialty.value}) reviewing synthesis with model: {self.model_key}")

        # Prepare system message for review
        system_message = ( f"You are a {self.specialty.value} specialist participating in a multidisciplinary team analysis for {task_type}. "
                      f"Review the result of synthesized analysis and determine if you agree with it. "
                      f"Your output should be in JSON format, including: "
                      f"1. 'agree': A boolean value (true/false) indicating whether you agree with the synthesis. "
                      f"2. 'reason': Your rationale for agreeing or disagreeing, based on your specialty expertise (2-3 sentences, concise, avoid repetition)."
                      f"3. 'answer': Your own probability value between 0 and 1 for {task_type}, representing the probability that the current evidence supports for {task_type}."
                        "IMPORTANT: Return ONLY a valid JSON object. It must NOT contain nested JSON, arrays, repeated phrases, or markdown. "
                        "IMPORTANT: Avoid using code or function-style notation."
                        "IMPORTANT: Please respond in English only. "
                        f"Example format: {{\"agree\": true, \"reason\": \"Your reasoning as a single string\", \"answer\": 0.65}} ")

        # Prepare user message
        user_message = f'''The result of the synthesized analysis is: {synthesis.get('explanation', '')}.
                        In addition, there is some additional information derived from AI tools:
                        ECG parameters:
                        {itemOther.get('ECGPeremater1', '')}
                        {itemOther.get('ECGPeremater2', '')}

                        The expert assessments are the most reliable reference for heart failure diagnosis. When performing HF diagnosis, please prioritise these results:
                        {itemOther.get('expert', '')} Here, "ecgecho" refers to an expert conclusion derived from jointly analyzing both ECG and echocardiographic data.

                        Note: Some of information above are from AI models and may contain errors or approximations. Do not rely solely on any single parameter for conclusions, unless it is an expert opinion.
                        Based on the above information, along with the A4C echocardiogram segmentation video and the ECG heartbeat waveform image, do you agree with the synthesized interpretation? Please provide your response in JSON format.
                        '''

                        
        max_retries = 5
        attempt = 0
        while attempt < max_retries:
            attempt += 1
            try:
                # Call LLM with retry mechanism
                response_text = self.call_llm(system_message, user_message, item=itemOther)
                # Parse response
                result = json.loads(preprocess_response_string(response_text))
                print(f"Doctor {self.agent_id} review successfully parsed")
                # Normalize agree field
                if isinstance(result.get("agree"), str):
                    result["agree"] = result["agree"].lower() in ["true", "yes"]
                # Ensure answer is a float between 0 and 1 if present
                if 'answer' in result:
                    try:
                        answer_value = float(result['answer'])
                        result['answer'] = max(0.0, min(1.0, answer_value))
                    except (ValueError, TypeError):
                        # If conversion fails, remove the answer field
                        del result['answer']
                return result
            except json.JSONDecodeError:
                if attempt == max_retries:
                    result = {'agree': None, 'answer': 0.5, 'reason': f"Doctor {self.agent_id} review is not valid JSON."}
                    return result
                else:
                    print(f"Attempt {attempt} failed to parse JSON, retrying...")
                    time.sleep(1)
                
class MetaAgent(BaseAgent):
    def __init__(self, orchestrator: Orchestrator):
        self.Orch = orchestrator
        self.agent_id = "MetaAgent"
    def synthesize_ehr_analyses(self,
                              doctor_opinions: List[Dict[str, Any]],
                              doctor_specialties: List[MedicalSpecialty],
                              task_type: str,
                              current_round: int = 1) -> Dict[str, Any]:
        print(f"Meta agent synthesizing round {current_round} analyses with {self.agent_id}")
        system_message = (
                        f"You are a clinical coordinator synthesizing specialist analyses of ({task_type}) during round {current_round} of a multidisciplinary consultation."
                        f"Your task is to produce a concise synthesis of their interpretations without making a final probability."
                       f"Your output should be in JSON format, including:"
                      f"1. 'explanation': summarizes all perspectives in a balanced way (2-3 sentences, concise, avoid repetition)."
                     "IMPORTANT: Return ONLY a valid JSON object. It must NOT contain nested JSON, arrays, repeated phrases, or markdown."
                    "IMPORTANT: Avoid using code or function-style notation."
                    "IMPORTANT: Please respond in English only. "
)

        # Format doctors' opinions as input
        formatted_opinions = []
        for i, (opinion, specialty) in enumerate(zip(doctor_opinions, doctor_specialties)):
            if 'explanation' in opinion:
                formatted_opinion = f"Specialist {i+1} ({specialty.value}):\n"
                formatted_opinion += f"Explanation: {opinion.get('explanation', '')}\n"
                formatted_opinion += f"Probability: {opinion.get('answer', 'Not provided')}\n"
                formatted_opinions.append(formatted_opinion)
                
            else:
                formatted_opinion = f"Specialist {i+1} ({specialty.value}):\n"
                formatted_opinion += f"Agreement with the previous prediction: {'Yes' if opinion.get('agree') else 'No'}\n"
                formatted_opinion += f"Explanation: {opinion.get('reason', '')}\n"
                formatted_opinion += f"Probability: {opinion.get('answer', 'Not provided')}\n"
                formatted_opinions.append(formatted_opinion)

            opinions_text = "\n".join(formatted_opinions)

        # Prepare user message with all opinions
        user_message = ( f"Round {current_round} Specialists' Analyses for {task_type}:\n{opinions_text}\n"
                      f"Please synthesize these analyses into a coherent summary. Do NOT provide a final probability, but JSON format with ONLY an 'explanation' field.")

        max_retries = 5
        attempt = 0
        while attempt < max_retries:
            attempt += 1
            try:
                # Call LLM with retry mechanism
                response_text = self.Orch.analyze(system_message, user_message, item=[])
                # Parse response
                result = json.loads(preprocess_response_string(response_text))
                print("Meta agent synthesis successfully parsed")
                # Ensure there's no answer in the result
                if "answer" in result:
                    del result["answer"]
                if "explanation" not in result:
                    result["explanation"] = "No explanation provided in the synthesis."
                return result
            except json.JSONDecodeError:
                if attempt == max_retries:
                    result = {'explanation': f"MetaAgent {self.agent_id} response is not valid JSON."}
                    return result
                else:
                    print(f"Attempt {attempt} failed to parse JSON, retrying...")
                    time.sleep(1)

class DecisionMakingAgent(BaseAgent):
    def __init__(self, orchestrator: Orchestrator):
        self.Orch = orchestrator
        self.agent_id = "DecisionMaking"
       
    def make_prediction(self,
                      user_prompt: str,
                      task_type: str,
                      item=[]) -> Dict[str, Any]:
        print(f"Decision making agent generating final {task_type} probability prediction")

        system_message = (
                        f"You are the final decision maker for the Multidisciplinary Cardiac Team's discussion regarding {task_type}."
                        f"Your task is to comprehensively evaluate all specialists' opinions, reviews, and synthesized summaries to make an accurate and balanced decision. "
                        f"Your output must be in JSON format, including: "
                        f"1. 'explanation': Final reasoning that justifies your decision (2-3 sentences, concise, avoid repetition). "
                        f"2. 'answer': A value between 0 and 1 representing the probability that the current evidence supports {task_type}; values > 0.5 indicate support, while values ≤ 0.5 indicate no support."
                        "IMPORTANT: Return ONLY a valid JSON object. It must NOT contain nested JSON, arrays, repeated phrases, or markdown. "
                        "IMPORTANT: Avoid using code snippets, function-style notation"
                        "IMPORTANT: Please respond in English only. "
                        "Example format: {\"explanation\": \"Your analysis as a single string\", \"answer\": 1}"
                    )

        user_prompt += f"Based on the above information, please provide your final decision for {task_type} in JSON format, including 'explanation' and 'answer' fields. \n"

        max_retries = 5
        attempt = 0
        while attempt < max_retries:
            attempt += 1
            try:
                # Call LLM with retry mechanism
                response_text = self.Orch.analyze(system_message, user_prompt, item=item)
                result = json.loads(preprocess_response_string(response_text))
                print("Decision making agent response successfully parsed")

                # Ensure answer is a float between 0 and 1
                if 'answer' in result:
                    answer_value = float(result['answer'])
                    result['answer'] = max(0.0, min(1.0, answer_value))

                else:
                    result['answer'] = 0.5
                return result
            except json.JSONDecodeError:
                if attempt == max_retries:
                    result = {'answer': 0.5, 'explanation': 'Default answer due to repeated JSON parse failures.'}
                    return result
                else:
                    print(f"Attempt {attempt} failed to parse JSON, retrying...")
                    time.sleep(1)
                    
class MDTConsultation:
    def __init__(self,
                max_rounds: int = 2,
                model_key: str = "InfeMedGemmaVLM",
                doctor_model_key: list = ["InfeMedGemmaVLM","InfeMedGemmaVLM"]):
        self.max_rounds = max_rounds
        self.model_key = model_key
        self.doctor_model_key = doctor_model_key
        
        self.Orch = Orchestrator("CardiacAI", "Orchestrator", model_key)

        # Initialize expert gatherer agent/ deepseek
        self.expert_gatherer = ExpertGathererAgent(self.Orch)

        # Initialize other agents (doctors will be initialized dynamically)
        self.doctor_agents = []
        self.doctor_specialties = []

        # Initialize meta agent/ deepseek for inter
        self.meta_agent = MetaAgent(self.Orch)

        # Initialize decision making agent/deepseek
        self.decision_agent = DecisionMakingAgent(self.Orch)

        print(f"Initialized consultation: max_rounds={max_rounds}, model={model_key}")

    def _initialize_doctor_agents(self, specialties: List[MedicalSpecialty]):
        """Initialize doctor agents with the given specialties."""
        self.doctor_agents = []
        for idx, specialty in enumerate(specialties):
            agent_id = f"doctor_{idx+1}"
            doctor_agent = DoctorAgent(agent_id, specialty, self.doctor_model_key[idx])
            self.doctor_agents.append(doctor_agent)
        self.doctor_specialties = specialties

    def run_consultation(self, qid: str, question: str, task_type: str, item,itemOther) -> Dict[str, Any]:
        start_time = time.time()

        print(f"Starting consultation for case {qid}, task: {task_type}")
        print(f"Question length: {len(question)} characters")

        # Step 1: Gather relevant domain experts for this data
        specialties = self.expert_gatherer.gather_ehr_domain_experts(question,task_type,item)
        print(f"Gathered specialties: {[s.value for s in specialties]}")

        # Initialize doctor agents with these specialties
        self._initialize_doctor_agents(specialties)

        # Case consultation history
        case_history = {
            "qid": qid,
            "task_type": task_type,
            "selected_specialties": [s.value for s in specialties],
            "rounds": []
        }

        current_round = 0
        final_decision = None
        consensus_reached = False
        r_d = []

        while current_round < self.max_rounds and not consensus_reached:
            current_round += 1
            rPrevious = next(
                                (
                                    {
                                        "synthesis1": r.get("synthesis1"),
                                        "synthesis2": r.get("synthesis2")
                                    }
                                    for r in case_history.get("rounds", []) if r.get("round") == current_round - 1
                                ),
                                None
                            )

            print(f"Starting round {current_round}")

            round_data = {"round": current_round, "opinions": [], "synthesis1": None, "reviews": [],"synthesis2": None,}

            # Step 2: Each doctor analyzes the data
            doctor_opinions = []
            for i, doctor in enumerate(self.doctor_agents):
                print(f"Doctor {i+1} ({doctor.specialty.value}) analyzing")
                opinion = doctor.analyze_dot(question, task_type,item,rPrevious)
                doctor_opinions.append(opinion)
                round_data["opinions"].append({
                    "doctor_id": doctor.agent_id,
                    "specialty": doctor.specialty.value,
                    "opinion": opinion
                })

                print(f"Doctor {i+1} probability prediction: {opinion.get('answer', 'Not provided')}")

            # Step 3: Meta agent synthesizes analyses without providing a probability
            print("Meta agent synthesizing analyses")
            synthesis = self.meta_agent.synthesize_ehr_analyses(doctor_opinions, self.doctor_specialties, task_type, current_round)
            round_data["synthesis1"] = synthesis

            print("Meta agent synthesis created")

            # Step 4: Doctors review synthesis
            doctor_reviews = []
            all_agree = True
            for i, doctor in enumerate(self.doctor_agents):
                print(f"Doctor {i+1} ({doctor.specialty.value}) reviewing synthesis")
            
                review = doctor.review_synthesis(synthesis, task_type,itemOther)
                doctor_reviews.append(review)
                round_data["reviews"].append({
                    "doctor_id": doctor.agent_id,
                    "specialty": doctor.specialty.value,
                    "review": review
                })

                agrees = review.get('agree', False)
                all_agree = all_agree and agrees

                print(f"Doctor {i+1} agrees: {'Yes' if agrees else 'No'}")

            # Add round data to history
            case_history["rounds"].append(round_data)
            
            # step 5 add synthesis to next round
            synthesis = self.meta_agent.synthesize_ehr_analyses(doctor_reviews, self.doctor_specialties, task_type, current_round)
            round_data["synthesis2"] = synthesis
            
            # for decision making agent to make final decision
            r_d.append(round_data)

            # If all doctors agree or this is the last round, make final decision
            if all_agree or current_round == self.max_rounds:
                # Step 5: Decision making agent provides final probability prediction
                print("Decision making agent generating final probability prediction")
                user_prompt = generate_multiround_prompt(r_d)
                final_decision = self.decision_agent.make_prediction(user_prompt, task_type)

                consensus_reached = all_agree

                if all_agree:
                    print("Consensus reached")
                else:
                    print("Max rounds reached without consensus")

                break
            # add synthesis to next round
            print("No consensus reached, continuing to next round")
        print(f"Final probability prediction: {final_decision.get('answer', 'Not provided')}")
        # Calculate processing time
        processing_time = time.time() - start_time

        # Add final decision to history
        case_history["final_decision"] = final_decision
        case_history["consensus_reached"] = consensus_reached
        case_history["total_rounds"] = current_round
        case_history["processing_time"] = processing_time
        return case_history
    
    def close_agents(self):
        for doctor in self.doctor_agents:
            doctor.close()
        self.Orch.close()


def discussion(task_name,filename,label,textProcessor_1,echoProcessor_1,ecgPeremater,ecgProcessor_1,save_seg,HFLabEcgEchoExpert,
                image_path, video_path, save_beats,
                model_key="InfeMedGemmaLLM",
                doctor_model_key=["InfeMedGemmaVLM","InfeQwenVLM"],
                logs_dir=None):

    set_seed(0)
    item = get_echo_ivpd(echoProcessor_1, image_path, video_path)
    item["question"] = (
                        "Please analyze the following clinical data.\n\n"
                        "Echocardiographic views: " + ', '.join(item['view_descriptions']) + ".\n\n"
                        "Laboratory findings:\n" + textProcessor_1 + "\n\n"
                        + "for " + task_name + ".\n\n")
    item["qid"] = filename
    item["task_name"] = task_name
    
    itemOther = {}
    itemOther["ECGPeremater1"]  = ecgPeremater
    itemOther["image_paths"] = load_paths(save_beats)
    itemOther["ECGPeremater2"] = ecgProcessor_1
    itemOther["video_paths"] = load_paths(save_seg)
    itemOther["expert"] = HFLabEcgEchoExpert
    result_path = os.path.join(logs_dir, f"{task_name}-teamResult.json")
   
    # Initialize consultation
    mdt = MDTConsultation(
        max_rounds=2,  
        model_key=model_key,
        doctor_model_key = doctor_model_key)

    # Run consultation
    result = mdt.run_consultation(
        qid=str(item["qid"]),
        question=item.get("question"),
        task_type=str(item.get("task_name")),
        item=item,
        itemOther=itemOther)
    
    mdt.close_agents()

    # Add output to the original item and save
    item_result = {
        "qid": str(item["qid"]),
        "timestamp": int(time.time()),
        "task_name": task_name,
        "ground_truth": int(label),
        "predicted_value": result["final_decision"]["answer"],
        "case_history": result
    }
    save_json(item_result, result_path)
    
    item_result1 = {
        "qid": str(item["qid"]),
        "task_name": task_name,
        "predicted_value": result["final_decision"]["answer"],
        "case_history": result
    }
    return item_result1
