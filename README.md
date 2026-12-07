# Elastic Scaling and Load Balancing Simulation

Supporting code and data for the final report *Elastic Scaling and Load Balancing for Cloud-Native Web Services under Bursty Workloads: A Simulation-Based Evaluation* (Introduction to Cloud Computing).

The study compares static, reactive and predictive scaling policies, together with three load-balancing algorithms, under a bursty web workload. The simulator and all result files are included here so the numbers can be checked.

## Repository contents

| Path | Contents |
| --- | --- |
| `final_report_simulation.py` | Discrete-event simulator with six experiment groups (E1-E6). Produces the CSV files and the analysis figures. |
| `final_report_results.csv` | Raw results: 115 configuration/seed runs across 23 configurations. |
| `final_report_summary.txt` | Mean and standard deviation for each configuration. |
| `final_report_timeseries.csv` | Per-window values for the three representative policy runs. |
| `figures/` | The 31 images used in the report. |
| `requirements.txt` | Python dependencies. |

## Running the simulation

```bash
pip install -r requirements.txt
python3 final_report_simulation.py
```

The script uses fixed seeds (11, 22, 33, 44, 55). Re-running it produces identical CSV files.

## Main results

| Policy | Mean response time | SLA violations | Cost per 10 min |
| --- | --- | --- | --- |
| Static | 50.43 s | 86.3% | USD 0.1000 |
| Reactive | 6.95 s | 55.5% | USD 0.1141 |
| Predictive | 0.348 s | 12.8% | USD 0.1290 |

Least connections was the best load balancer: P95 = 0.419 s and 1.7% violations. The time-series results show that predictive control provisions capacity before the burst, while reactive control waits for a threshold and then pays for a 15 s startup delay.

GONI OSMAN, Student ID 202353080012, Nanjing University of Information Science and Technology.
