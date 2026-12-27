# Data: event logs

Raw data (`data/raw/`) and processed data (`data/processed/`) are never committed. Agent traces are described in `TRACES.md`.

`make data` downloads what is missing, verifies it, and writes `data/processed/<dataset>/` and `data/stats/eventlogs_<dataset>.json`. It stops with an error if any file cannot be fetched or does not match.

## Status on 2026-12-27

| Dataset | Role | State |
|---|---|---|
| BPI Challenge 2012 | primary | obtained, verified |
| BPI Challenge 2017 | primary | obtained, verified |
| Sepsis Cases | robustness | obtained, verified |
| Road Traffic Fine Management Process | robustness | obtained, verified |
| Hospital Billing | not used | not obtained (host outage); no label code; dropped, see `PREREGISTRATION.md` deviation 9 |
| BPI Challenge 2015 (five logs) | not used | not obtained (host outage); no label code; dropped, see `PREREGISTRATION.md` deviation 9 |

On that day the 4TU.ResearchData site showed a maintenance page, and the file host of 4TU's deposit on Figshare answered HTTP 504 for every file tried. Three files came from Internet Archive captures of 4TU's own download addresses. The archive then went offline part-way through BPI Challenge 2017, so that file came from a public copy on GitHub (repository `linde9821/epa-visualizer`, pinned to commit `91140284`). Its size (29,658,747 bytes) and MD5 (`10b37a2f78e870d78406198403ff13d2`) equal the values 4TU publishes for the deposit, so it is the same file. `make data` fetches the four logs in use.

The manager ran the BPI Challenge 2017 code on the real log on 2026-12-27. Labelled cases and positive shares match the benchmark's Table 6 (31,413 cases; .407/.118/.474 against .41/.12/.47), and the split matches Table 3 of the split paper (21,404 training-pool and 7,902 test cases; 2,040 and 1,754 partial cases).

## Where the bytes come from

1. The DOIs resolve to 4TU.ResearchData. The article numbers in the DOI registrations are those of 4TU's own deposit on Figshare, whose public API gives file names, sizes and MD5 sums.
2. The script asks the deposit's file host first. If that fails, and only for the three files listed in the script, it uses an Internet Archive capture of the official 4TU download address (three files came this way) or, for BPI Challenge 2017 only, the pinned public copy named above.
3. Whatever the route, a file is accepted only if its size and MD5 equal those published in the deposit. SHA-256 sums are then recorded in `checksums.sha256` and checked on every later run.

## Files

Downloaded on 2026-12-27. SHA-256 sums are in `checksums.sha256` and below.

**BPI Challenge 2012.** Creator: Boudewijn van Dongen (2012). https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f . Landing page: https://data.4tu.nl/articles/_/12689204/1
`BPI_Challenge_2012.xes.gz`, 3,342,406 bytes, `5cd9cc16b9bcb20bd4aae45666a5d87479ddbf47e6371618b6ad217174cecdf3`

**Sepsis Cases - Event Log.** Creator: Felix Mannhardt (2016). https://doi.org/10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460 . Landing page: https://data.4tu.nl/articles/_/12707639/1
`Sepsis Cases - Event Log.xes.gz`, 202,508 bytes, `709c52340306415952811b9b9c5dc6bcc8f8d47d583eba39df9a538459dc543a`

**Road Traffic Fine Management Process.** Creators: Massimiliano de Leoni, Felix Mannhardt (2015). https://doi.org/10.4121/uuid:270fd440-1057-4fb9-89a9-b699b47990f5 . Landing page: https://data.4tu.nl/articles/_/12683249/1
`Road_Traffic_Fine_Management_Process.xes.gz`, 3,454,978 bytes, `dc9e0e65c964c8ce2a720687ecf17d8204a5cced5db2267c717ed39ada665da8`

Not obtained (sizes from the deposit; no SHA-256 yet):

| Dataset | Creator | DOI | Landing page | File, bytes |
|---|---|---|---|---|
| BPI Challenge 2017 | Boudewijn van Dongen | 10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b | https://data.4tu.nl/articles/_/12696884/1 | `BPI Challenge 2017.xes.gz`, 29,658,747 |
| Hospital Billing - Event Log | Felix Mannhardt | 10.4121/uuid:76c46b83-c930-4798-a1c9-4be94dfeb741 | https://data.4tu.nl/articles/_/12705113/1 | `Hospital Billing - Event Log.xes.gz`, 6,615,825 |
| BPI Challenge 2015 Municipality 1 | Boudewijn van Dongen | 10.4121/uuid:a0addfda-2044-4541-a450-fdcc9fe16d17 | https://data.4tu.nl/articles/_/12709154/1 | `BPIC15_1.xes`, 41,227,060 |
| BPI Challenge 2015 Municipality 2 | Boudewijn van Dongen | 10.4121/uuid:63a8435a-077d-4ece-97cd-2c76d394d99c | https://data.4tu.nl/articles/_/12697349/1 | `BPIC15_2.xes`, 34,423,078 |
| BPI Challenge 2015 Municipality 3 | Boudewijn van Dongen | 10.4121/uuid:ed445cdd-27d5-4d77-a1f7-59fe7360cfbe | https://data.4tu.nl/articles/_/12718370/1 | `BPIC15_3.xes`, 46,768,886 |
| BPI Challenge 2015 Municipality 4 | Boudewijn van Dongen | 10.4121/uuid:679b11cf-47cd-459e-a6de-9ca614e25985 | https://data.4tu.nl/articles/_/12697898/1 | `BPIC15_4.xes`, 36,998,010 |
| BPI Challenge 2015 Municipality 5 | Boudewijn van Dongen | 10.4121/uuid:b32c6fe5-f212-4286-9774-58dd53511cf8 | https://data.4tu.nl/articles/_/12713285/1 | `BPIC15_5.xes`, 46,039,768 |

## Licence

Every landing page above states "4TU General Terms of Use" (https://doi.org/10.4121/resource:terms_of_use). The live pages were down, so this was read from archived copies of them, and agrees with the DOI registrations. The terms (August 2016) were read in full. In short: name the creators and cite the dataset; **non-commercial use only**; if data are passed on, the acknowledgement goes with them; **send 4TU.ResearchData the bibliographic details of any publication based on the data**; personal data only for historical, statistical or scientific research. This is not an open licence, so the logs are not redistributed here.

## How the logs are prepared

The rules, with the sentences and script lines they rest on, are in `src/eventjepa/realdata.py`.

- **Split** (Weytjens and De Weerdt 2021). Debiased: the end of the log and the start of the test set. The ends of the training set are left as they are, as in the paper. Test cases may have started before the test period; they count only through prefixes that end inside it. Take test data through `PreparedLog.prefixes`.
- **Prefixes.** A usable prefix holds only events with a timestamp strictly earlier than the first event that reveals the label.
- **Known limits.** The strict rule removes slow cases from training and validation. In the traffic log this leaves 15 positive cases among 12,459 in validation, against 46% in training and test. In BPI 2012, 274 labelled validation cases remain, so 1% of them is 2 cases.
