import neurokit2 as nk
import numpy as np
import wfdb
import matplotlib.pyplot as plt
import io
import base64
from PIL import Image
def calculate_ecg_measurements(ecg_signal, info, sampling_rate):
    def calculate_st_deviation(ecg_signal, info, sampling_rate):
        s_peaks = info['ECG_S_Peaks']
        r_peaks = info['ECG_R_Peaks']
        
        st_deviations = []
        
        for i, s_peak in enumerate(s_peaks):
            if np.isnan(s_peak) or i >= len(r_peaks) or np.isnan(r_peaks[i]):
                continue
                
            r_peak = r_peaks[i]
            st_point = int(s_peak + 0.08 * sampling_rate)
            if st_point >= len(ecg_signal):
                continue

            baseline_start = int(r_peak - 0.1 * sampling_rate)
            baseline_end = int(r_peak - 0.04 * sampling_rate)
            
            if baseline_start < 0 or baseline_end >= len(ecg_signal):
                continue
            
            baseline_voltage = np.mean(ecg_signal[baseline_start:baseline_end])
            st_voltage = ecg_signal[st_point]
            st_deviation = st_voltage - baseline_voltage
            
            st_deviations.append(st_deviation)
        return st_deviations

    def remove_extremes_and_average(data):
        if len(data) <= 2:
            return None  
        data_copy = list(data)
        data_copy.remove(max(data_copy)) 
        data_copy.remove(min(data_copy)) 
        return round(sum(data_copy) / len(data_copy), 2)

    # P wave duration (P onset to P offset)
    p_times = [(pe - ps) / sampling_rate * 1000 
               for ps, pe in zip(info['ECG_P_Onsets'], info['ECG_P_Offsets'])
               if not (np.isnan(ps) or np.isnan(pe))]

    # R wave duration (R onset to R offset)
    r_times = [(re - rs) / sampling_rate * 1000 
               for rs, re in zip(info['ECG_R_Onsets'], info['ECG_R_Offsets'])
               if not (np.isnan(rs) or np.isnan(re))]

    # T wave duration (T onset to T offset)
    t_times = [(te - ts) / sampling_rate * 1000 
               for ts, te in zip(info['ECG_T_Onsets'], info['ECG_T_Offsets'])
               if not (np.isnan(ts) or np.isnan(te))]

    # P peak to R peak interval
    pr_times = [(r - p) / sampling_rate * 1000 
                for p, r in zip(info['ECG_P_Peaks'], info['ECG_R_Peaks'])
                if not (np.isnan(p) or np.isnan(r))]

    # R peak to T peak interval
    rt_times = [(t - r) / sampling_rate * 1000 
                for r, t in zip(info['ECG_R_Peaks'], info['ECG_T_Peaks'])
                if not (np.isnan(t) or np.isnan(r))]

    # RR interval
    rr_times = [(info['ECG_R_Peaks'][i+1] - info['ECG_R_Peaks'][i]) / sampling_rate * 1000 
                for i in range(len(info['ECG_R_Peaks'])-1)
                if not (np.isnan(info['ECG_R_Peaks'][i]) or np.isnan(info['ECG_R_Peaks'][i+1]))]

    # ST deviation
    st_deviations = calculate_st_deviation(ecg_signal, info, sampling_rate)

    # Calculate averages
    p_avg = remove_extremes_and_average(p_times) if p_times else None
    r_avg = remove_extremes_and_average(r_times) if r_times else None  
    t_avg = remove_extremes_and_average(t_times) if t_times else None
    pr_avg = remove_extremes_and_average(pr_times) if pr_times else None  
    rt_avg = remove_extremes_and_average(rt_times) if rt_times else None
    rr_avg = remove_extremes_and_average(rr_times) if rr_times else None
    st_avg = remove_extremes_and_average(st_deviations) if st_deviations else None

    # Return results
    results = {
        "P_wave_duration": p_avg,      # ms
        "R_wave_duration": r_avg,      # ms  
        "T_wave_duration": t_avg,      # ms
        "P_to_R_interval": pr_avg,     # ms
        "R_to_T_interval": rt_avg,     # ms
        "RR_interval": rr_avg,         # ms
        "ST_deviation": st_avg,        # mV
        
        "P_wave_duration_raw": [round(x, 2) for x in p_times],      # ms (all measurements)
        "R_wave_duration_raw": [round(x, 2) for x in r_times],      # ms (all measurements)
        "T_wave_duration_raw": [round(x, 2) for x in t_times],      # ms (all measurements)
        "P_to_R_interval_raw": [round(x, 2) for x in pr_times],     # ms (all measurements)
        "R_to_T_interval_raw": [round(x, 2) for x in rt_times],     # ms (all measurements)
        "RR_interval_raw": [round(x, 2) for x in rr_times],         # ms (all measurements)
        "ST_deviation_raw": [round(x, 4) for x in st_deviations],
    }
    
    return results


def _find_best_lead(lead_analyses):
    best_lead = None
    best_quality = 0
    
    # ：II > V5 > I > V1 > 
    priority_leads = ['II', 'V5', 'I', 'V1', 'V2', 'V3', 'V4', 'V6', 'aVL', 'aVF', 'III', 'aVR']
    
    for lead in priority_leads:
        if lead in lead_analyses:
            analysis = lead_analyses[lead]
            if (analysis.get('analysis_status') == 'success' and 
                analysis.get('signal_quality', 0) > 0.6 and
                analysis.get('total_beats', 0) > 5):
                return lead
    
    for lead_name, analysis in lead_analyses.items():
        quality = analysis.get('signal_quality', 0)
        if quality > best_quality and analysis.get('analysis_status') == 'success':
            best_quality = quality
            best_lead = lead_name
    
    return best_lead

def _find_hrv_lead(lead_analyses):
    for lead in ['II', 'I', 'V5']:
        if lead in lead_analyses:
            analysis = lead_analyses[lead]
            if (analysis.get('analysis_status') == 'success' and 
                analysis.get('signal_quality', 0) > 0.5 and
                analysis.get('total_beats', 0) > 10):
                return lead
    return None

def _check_beat_consistency(all_beats):
    if len(all_beats) < 2:
        return 'Insufficient data'
    
    valid_beats = [b for b in all_beats if b > 0]
    if len(valid_beats) < 2:
        return 'Most leads failed'
    
    mean_beats = np.mean(valid_beats)
    std_beats = np.std(valid_beats)
    
    if std_beats / mean_beats < 0.1:
        return 'Excellent consistency'
    elif std_beats / mean_beats < 0.2:
        return 'Good consistency'
    else:
        return 'Poor consistency - check signal quality'

def _extract_hrv_time(hrv_time):
    try:
        if hrv_time.empty:
            return {}
        
        return {
            'RMSSD': float(hrv_time['HRV_RMSSD'].iloc[0]) if 'HRV_RMSSD' in hrv_time.columns and not hrv_time['HRV_RMSSD'].isna().iloc[0] else None,
            'SDNN': float(hrv_time['HRV_SDNN'].iloc[0]) if 'HRV_SDNN' in hrv_time.columns and not hrv_time['HRV_SDNN'].isna().iloc[0] else None,
            'pNN50': float(hrv_time['HRV_pNN50'].iloc[0]) if 'HRV_pNN50' in hrv_time.columns and not hrv_time['HRV_pNN50'].isna().iloc[0] else None
        }
    except Exception:
        return {}

def _extract_hrv_frequency(hrv_frequency):
    try:
        if hrv_frequency.empty:
            return {}
        
        return {
            'LF': float(hrv_frequency['HRV_LF'].iloc[0]) if 'HRV_LF' in hrv_frequency.columns and not hrv_frequency['HRV_LF'].isna().iloc[0] else None,
            'HF': float(hrv_frequency['HRV_HF'].iloc[0]) if 'HRV_HF' in hrv_frequency.columns and not hrv_frequency['HRV_HF'].isna().iloc[0] else None,
            'LF_HF_Ratio': float(hrv_frequency['HRV_LFHF'].iloc[0]) if 'HRV_LFHF' in hrv_frequency.columns and not hrv_frequency['HRV_LFHF'].isna().iloc[0] else None
        }
    except Exception:
        return {}


def ECG_lead_analysis_agent(ecg_signal, sampling_rate, lead_name):
    try:
        ecg_cleaned = nk.ecg_clean(ecg_signal, sampling_rate=sampling_rate, method="neurokit")
        quality = nk.ecg_quality(ecg_cleaned, sampling_rate=sampling_rate)
        if isinstance(quality, (list, np.ndarray)):
            quality = float(quality[0]) if len(quality) > 0 else 0.0
        else:
            quality = float(quality)
            
        _, info = nk.ecg_process(ecg_cleaned, sampling_rate=sampling_rate)

        r_peaks = info.get('ECG_R_Peaks', [])
        total_beats = len(r_peaks)
        
        result = {
            'lead_name': lead_name,
            'signal_quality': quality,
            'total_beats': total_beats, 
            'hrv_time_domain': {},
            'hrv_frequency_domain': {},
            'analysis_status': 'failed',
            'wave_duration': {}
        }
        
        if total_beats < 5:
            result['error'] = f'Insufficient R peaks detected: {total_beats} beats'
            return result
        
        try:
            hrv_time = nk.hrv_time(info, sampling_rate=sampling_rate)
            hrv_frequency = nk.hrv_frequency(info, sampling_rate=sampling_rate)
            result['hrv_time_domain'] = _extract_hrv_time(hrv_time)
            result['hrv_frequency_domain'] = _extract_hrv_frequency(hrv_frequency)
        except Exception as e:
            result['hrv_error'] = str(e)
        
        try:
            heartbeats_data = plot_heartbeats_simple(ecg_cleaned, r_peaks, sampling_rate,lead_name)
            result['heartbeat_image'] = heartbeats_data
        except:
            pass

        result['wave_duration'] = calculate_ecg_measurements(ecg_cleaned, info, sampling_rate)
        result['analysis_status'] = 'success'
        return result
        
    except Exception as e:
        return {
            'lead_name': lead_name,
            'signal_quality': 0.0,
            'total_beats': 0, 
            'hrv_time_domain': {},
            'hrv_frequency_domain': {},
            'analysis_status': 'failed',
            'wave_duration': {}
        }

def get_ecg_report(results):
    record_info = results.get('record_info', {})
    summary = results.get('summary', {})
    best_lead = summary.get('best_lead_for_analysis', '')
    best_lead_analysis = results.get('lead_analyses', {}).get(best_lead, {})
    wave = best_lead_analysis.get('wave_duration', {})
    
    hrv_lead_analysis = summary.get('hrv_analysis_lead', '')
    hrv_time = results.get('lead_analyses', {}).get(hrv_lead_analysis, {}).get('hrv_time_domain', {}) 
    hrv_freq = results.get('lead_analyses', {}).get(hrv_lead_analysis, {}).get('hrv_frequency_domain', {})
    

    report = (
        f"12 lead ECG Record Information:\n"
        f"Sampling rate: {record_info.get('sampling_rate', 'N/A')} Hz\n"
        f"Duration: {record_info.get('duration_sec', 'N/A')} seconds\n"
        f"Summary:\n"
        f"Overall ECG quality: {summary.get('overall_ecg_quality', 'N/A')}\n"
        f"Best lead for analysis: Lead {best_lead}\n"
        f"Lead used for HRV analysis: Lead {summary.get('hrv_analysis_lead', 'N/A')}\n"
        f"Average beats per lead: {summary.get('average_beats_per_lead', 'N/A')}\n"
        f"Beat detection consistency: {summary.get('consistent_beat_detection', 'N/A')}\n"
        
        f"Best Lead ({best_lead}) Analysis:\n"
        f"Signal quality: {round(best_lead_analysis.get('signal_quality', 0), 2)} (scale 0-1)\n"
        f"Total beats detected: {best_lead_analysis.get('total_beats', 'N/A')}\n"
        f"Best Lead {best_lead} Wave Duration Parameters (in milliseconds):\n"
        f"P wave duration: {wave.get('P_wave_duration', 'N/A')} ms\n"
        f"R wave duration: {wave.get('R_wave_duration', 'N/A')} ms\n"
        f"T wave duration: {wave.get('T_wave_duration', 'N/A')} ms\n"
        f"P to R interval: {wave.get('P_to_R_interval', 'N/A')} ms\n"
        f"R to T interval: {wave.get('R_to_T_interval', 'N/A')} ms\n"
        f"RR interval: {wave.get('RR_interval', 'N/A')} ms\n"
        f"ST deviation: {wave.get('ST_deviation', 'N/A')} mV\n"
        
        f"Lead {hrv_lead_analysis} HRV Time Domain Metrics:\n"
        f"RMSSD: {hrv_time.get('RMSSD', 'N/A')}\n"
        f"SDNN: {hrv_time.get('SDNN', 'N/A')}\n"
        f"pNN50: {hrv_time.get('pNN50', 'N/A')}\n"
        f"Lead {hrv_lead_analysis} HRV Frequency Domain Metrics:\n"
        f"LF: {hrv_freq.get('LF', 'N/A')}\n"
        f"HF: {hrv_freq.get('HF', 'N/A')}\n"
        f"LF/HF Ratio: {hrv_freq.get('LF_HF_Ratio', 'N/A')}\n")
    return report

def ECGPeremater(ecgpath,save_beats):
    try:
        record = wfdb.rdrecord(ecgpath)
        sampling_rate = record.fs
        
        lead_names = record.sig_name
        
        if hasattr(record, 'sig_name') and record.sig_name:
            lead_names = record.sig_name[:record.p_signal.shape[1]]
        
        results = {
            'record_info': {
                'sampling_rate': int(sampling_rate),
                'duration_sec': float(record.p_signal.shape[0] / sampling_rate),
                'total_leads': record.p_signal.shape[1]
            },
            'lead_analyses': {},
            'summary': {
                'successful_leads': 0,
                'failed_leads': 0,
                'average_quality': 0.0,  
                'total_beats_per_lead': {}, 
                'overall_ecg_quality': 'Poor',  
                'best_lead_for_analysis': None,
                'hrv_analysis_lead': None,
            }
        }
        
        qualities = []
        all_beats = []
        
        for i, lead_name in enumerate(lead_names):
            if i < record.p_signal.shape[1]:
                ecg_signal = record.p_signal[:, i]
                
                lead_result = ECG_lead_analysis_agent(ecg_signal, sampling_rate, lead_name)
                results['lead_analyses'][lead_name] = lead_result
                
                if lead_result['analysis_status'] == 'success':
                    results['summary']['successful_leads'] += 1
                else:
                    results['summary']['failed_leads'] += 1
                
                qualities.append(lead_result['signal_quality'])
                all_beats.append(lead_result['total_beats'])
                
                results['summary']['total_beats_per_lead'][lead_name] = lead_result['total_beats']
  
        
        if qualities:
            avg_quality = float(np.mean(qualities))
            results['summary']['average_quality'] = avg_quality
            
            if avg_quality >= 0.8:
                results['summary']['overall_ecg_quality'] = 'Excellent'
            elif avg_quality >= 0.6:
                results['summary']['overall_ecg_quality'] = 'Good'
            elif avg_quality >= 0.4:
                results['summary']['overall_ecg_quality'] = 'Fair'
            elif avg_quality >= 0.2:
                results['summary']['overall_ecg_quality'] = 'Poor'
            else:
                results['summary']['overall_ecg_quality'] = 'Very Poor'
        
        # best
        best_lead = _find_best_lead(results['lead_analyses'])
        results['summary']['best_lead_for_analysis'] = best_lead
        
        # HRV
        hrv_lead = _find_hrv_lead(results['lead_analyses'])
        results['summary']['hrv_analysis_lead'] = hrv_lead
        
        if all_beats:
            results['summary']['average_beats_per_lead'] = float(np.mean(all_beats))
            results['summary']['consistent_beat_detection'] = _check_beat_consistency(all_beats)
        
        image_b64 = results['lead_analyses'][best_lead].get('heartbeat_image') # ['II', 'I', 'V5']
        # description = describe_ecg_facts(results)
        description = get_ecg_report(results)
        view_base64_image(image_b64, save_beats)
        
        print(description)
        return description
        
    except Exception as e:
        return {'error': f'12-lead ECG analysis failed: {str(e)}'}


def describe_ecg_facts(results):
    """
    ECG analysis description - Lead II complete data, all leads aggregated analysis
    """ 
    if 'error' in results:
        return f"ECG analysis failed: {results['error']}"
    
    # Extract basic facts
    record_info = results['record_info']
    summary = results['summary']
    lead_analyses = results['lead_analyses']
    
    # === RECORDING OVERVIEW ===
    overview = f"This ECG recording contains {record_info['total_leads']} leads with a duration of {record_info['duration_sec']} seconds, sampled at {record_info['sampling_rate']} Hz. Overall signal quality is rated as '{summary['overall_ecg_quality']}' with an average quality score of {summary['average_quality']:.2f}. Analysis was successful for {summary['successful_leads']} leads and failed for {summary['failed_leads']} leads."
    
    # Beat detection summary
    avg_beats = summary.get('average_beats_per_lead', 0)
    consistency = summary.get('consistent_beat_detection', 'Unknown')
    beat_summary = f"An average of {avg_beats:.0f} heartbeats were detected per lead with {consistency.lower()} across leads."
    
    # Best lead identification
    best_lead = summary.get('best_lead_for_analysis')
    hrv_lead = summary.get('hrv_analysis_lead')
    lead_info = ""
    if best_lead:
        lead_info += f"Lead {best_lead} was identified as the best quality lead for analysis. "
    if hrv_lead:
        lead_info += f"Heart rate variability analysis was performed using lead {hrv_lead}."
    
    # === LEAD II DETAILED ANALYSIS ===
    lead_ii_analysis = ""
    if 'II' in lead_analyses and lead_analyses['II']['analysis_status'] == 'success':
        analysis = lead_analyses['II']
        wave_data = analysis.get('wave_duration', {})
        quality_score = analysis.get('signal_quality', 0)
        beat_count = analysis.get('total_beats', 0)
        
        # Basic measurements
        measurements = []
        if wave_data.get('RR_interval'):
            rr_interval = wave_data['RR_interval']
            heart_rate = 60000 / rr_interval
            measurements.append(f"heart rate {heart_rate:.0f} bpm")
        
        if wave_data.get('P_wave_duration'):
            measurements.append(f"P wave duration {wave_data['P_wave_duration']:.1f} ms")
        
        if wave_data.get('R_wave_duration'):
            measurements.append(f"QRS duration {wave_data['R_wave_duration']:.1f} ms")
            
        if wave_data.get('P_to_R_interval'):
            measurements.append(f"PR interval {wave_data['P_to_R_interval']:.1f} ms")
            
        if wave_data.get('R_to_T_interval'):
            measurements.append(f"QT interval {wave_data['R_to_T_interval']:.1f} ms")
        
        if wave_data.get('ST_deviation') is not None:
            st_sign = "+" if wave_data['ST_deviation'] >= 0 else ""
            measurements.append(f"ST deviation {st_sign}{wave_data['ST_deviation']:.2f} mV")
        
        lead_ii_analysis = f"Lead II analysis (quality {quality_score:.3f}, {beat_count} beats) shows average measurements: {', '.join(measurements)}. "
        
        # Beat-to-beat variability
        variability_details = []
        if wave_data.get('P_wave_duration_raw'):
            p_values = [f"{v:.1f}" for v in wave_data['P_wave_duration_raw']]
            variability_details.append(f"P wave durations varied as {', '.join(p_values)} ms")
        
        if wave_data.get('RR_interval_raw'):
            rr_values = [f"{v:.1f}" for v in wave_data['RR_interval_raw']]
            variability_details.append(f"RR intervals were {', '.join(rr_values)} ms")
        
        if wave_data.get('ST_deviation_raw'):
            st_values = [f"{v:+.3f}" for v in wave_data['ST_deviation_raw']]
            variability_details.append(f"ST deviations measured {', '.join(st_values)} mV")
        
        if variability_details:
            lead_ii_analysis += f"Beat-to-beat analysis revealed: {'; '.join(variability_details)}."
    else:
        lead_ii_analysis = "Lead II analysis failed or was not available for detailed review."
    
    # === ALL LEADS AGGREGATED ANALYSIS ===
    successful_leads = []
    failed_leads = []
    
    for lead_name, analysis in lead_analyses.items():
        if analysis['analysis_status'] == 'success':
            successful_leads.append((lead_name, analysis))
        else:
            failed_leads.append(lead_name)
    
    aggregated_analysis = ""
    if successful_leads:
        # Calculate aggregated values for ALL successful leads (including II)
        def calculate_stats(measurement_name):
            values = []
            for lead_name, analysis in successful_leads:
                wave_data = analysis.get('wave_duration', {})
                if wave_data.get(measurement_name) is not None:
                    values.append(wave_data[measurement_name])
            if values:
                return np.mean(values), np.std(values), len(values)
            return None, None, 0
        
        # Heart rate analysis
        rr_avg, rr_std, rr_count = calculate_stats('RR_interval')
        hr_summary = ""
        if rr_avg:
            avg_hr = 60000 / rr_avg
            hr_std = (60000*rr_std)/(rr_avg**2)
            hr_summary = f"Heart rate averaged {avg_hr:.0f} ± {hr_std:.1f} bpm across {rr_count} leads. "
        
        # Key intervals analysis
        intervals_summary = ""
        pr_avg, pr_std, pr_count = calculate_stats('P_to_R_interval')
        qrs_avg, qrs_std, qrs_count = calculate_stats('R_wave_duration')
        qt_avg, qt_std, qt_count = calculate_stats('R_to_T_interval')
        
        interval_parts = []
        if pr_avg:
            interval_parts.append(f"PR intervals {pr_avg:.0f} ± {pr_std:.1f} ms")
        if qrs_avg:
            interval_parts.append(f"QRS durations {qrs_avg:.0f} ± {qrs_std:.1f} ms")
        if qt_avg:
            interval_parts.append(f"QT intervals {qt_avg:.0f} ± {qt_std:.1f} ms")
        
        if interval_parts:
            intervals_summary = f"Key cardiac intervals showed {', '.join(interval_parts)}. "
        
        # ST segment analysis
        st_abnormalities = []
        for lead_name, analysis in successful_leads:
            wave_data = analysis.get('wave_duration', {})
            st_val = wave_data.get('ST_deviation')
            if st_val is not None and abs(st_val) > 0.05:  # Only significant deviations
                st_sign = "+" if st_val >= 0 else ""
                st_abnormalities.append(f"{lead_name} {st_sign}{st_val:.2f} mV")
        
        st_summary = ""
        if st_abnormalities:
            st_summary = f"Notable ST segment deviations were observed in {', '.join(st_abnormalities)}. "
        else:
            st_summary = "No significant ST segment deviations were detected across leads. "
        
        # Quality distribution
        high_quality = len([l for l in successful_leads if l[1].get('signal_quality', 0) >= 0.8])
        good_quality = len([l for l in successful_leads if 0.6 <= l[1].get('signal_quality', 0) < 0.8])
        poor_quality = len([l for l in successful_leads if l[1].get('signal_quality', 0) < 0.6])
        
        quality_summary = f"Signal quality distribution included {high_quality} excellent leads (≥0.8), {good_quality} good leads (0.6-0.8), and {poor_quality} lower quality leads (<0.6)."
        
        aggregated_analysis = f"Comprehensive analysis of all {len(successful_leads)} successful leads revealed: {hr_summary}{intervals_summary}{st_summary}{quality_summary}"
    
    # === HRV ANALYSIS ===
    hrv_analysis = ""
    if hrv_lead and hrv_lead in lead_analyses:
        hrv_data = lead_analyses[hrv_lead].get('hrv_time_domain', {})
        if hrv_data and any(v is not None for v in hrv_data.values()):
            hrv_parts = []
            if hrv_data.get('RMSSD'):
                hrv_parts.append(f"RMSSD {hrv_data['RMSSD']:.1f} ms")
            if hrv_data.get('SDNN'):
                hrv_parts.append(f"SDNN {hrv_data['SDNN']:.1f} ms")
            if hrv_data.get('pNN50'):
                hrv_parts.append(f"pNN50 {hrv_data['pNN50']:.1f}%")
            
            if hrv_parts:
                hrv_analysis = f"Heart rate variability analysis from lead {hrv_lead} demonstrated {', '.join(hrv_parts)}."
    
    # === FAILED LEADS ===
    failed_summary = ""
    if failed_leads:
        failed_summary = f"Analysis failed for leads {', '.join(failed_leads)} due to poor signal quality or insufficient data."
    
    # Combine all sections into coherent paragraphs
    final_description = f"{overview} {beat_summary} {lead_info} {lead_ii_analysis} {aggregated_analysis} {hrv_analysis} {failed_summary}".strip()
    
    return final_description

# plot
def extract_heartbeats(cleaned_ecg, peaks, sampling_rate):
    heartbeats = nk.epochs_create(cleaned_ecg, 
                                  events=peaks, 
                                  epochs_start=-0.3, 
                                  epochs_end=0.4, 
                                  sampling_rate=sampling_rate)
    heartbeats = nk.epochs_to_df(heartbeats)
    return heartbeats
    
def plot_heartbeats_simple(cleaned_ecg, rpeaks, sampling_rate,lead_name):
    heartbeats = extract_heartbeats(cleaned_ecg, peaks=rpeaks, sampling_rate=sampling_rate)
    heartbeats_pivoted = heartbeats.pivot(index='Time', columns='Label', values='Signal')
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title(f"Lead {lead_name} Heart Beats")
    ax.set_xlabel("Time (seconds)")
    
    num_beats = len(heartbeats_pivoted.columns)
    colors = plt.cm.viridis(np.linspace(0, 1, num_beats))
    
    for i, col in enumerate(heartbeats_pivoted.columns):
        ax.plot(heartbeats_pivoted.index, heartbeats_pivoted[col], 
               color=colors[i], alpha=0.7)
    
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight')
    buffer.seek(0)
    image_b64 = base64.b64encode(buffer.getvalue()).decode()
    
    plt.close(fig)
    buffer.close()
    return image_b64

def view_base64_image(base64_string, save_beats=None):
    figsize=(10, 6)
    image_bytes = base64.b64decode(base64_string)
    image = Image.open(io.BytesIO(image_bytes))
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image)
    ax.axis('off')
    
    save_beats = save_beats + '/beats.png'
    with open(save_beats, 'wb') as f:
        f.write(image_bytes)
    print(f"Save to: {save_beats}")
    plt.close('all')