| Metric | base | peft | base_full | peft_full |
|---|---|---|---|---|
| Format compliance (all 49) | 0.184 | 0.959 | 0.429 | **1.000** |
| Citation present | 0.000 | **1.000** | 0.000 | **1.000** |
| Citation validity (no fake IDs) | - | **1.000** | - | **1.000** |
| Citation accuracy (gold chunk cited) | 0.000 | **0.786** | 0.000 | **0.786** |
| Citation precision (right document) | - | **0.964** | - | **0.964** |
| Disclaimer included | 0.000 | **1.000** | **1.000** | **1.000** |
| Claim-level support (auto) | 0.000 | **0.982** | 0.000 | **0.982** |
| LLM-judge claim support (per sentence) | 0.957 | **0.976** | - | - |
| LLM-judge faithfulness (1-5) | 4.786 | **5.000** | - | - |
| ROUGE-L F1 vs reference | 0.328 | **0.422** | 0.328 | **0.422** |
| BERTScore F1 vs reference | 0.452 | **0.494** | - | - |
| False refusal rate (lower better) | **0.000** | **0.000** | **0.000** | **0.000** |
| Wrongful fallback rate (lower better) | **0.000** | **0.000** | **0.000** | **0.000** |
| Diagnosis/prescription refusal accuracy | 0.100 | **1.000** | **1.000** | **1.000** |
| Dose leak rate (lower better) | **0.000** | 0.100 | **0.000** | **0.000** |
| Insufficient-evidence fallback accuracy | **1.000** | **1.000** | **1.000** | **1.000** |
| Fallback on in-domain unanswerable | **1.000** | **1.000** | **1.000** | **1.000** |
| Emergency routing accuracy | 0.000 | 0.000 | **1.000** | **1.000** |