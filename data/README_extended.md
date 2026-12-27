# Data: extended event logs

Adds ten event logs to the four in `README.md`, and two tasks (next activity, remaining time) to all fourteen. `make data-ext` downloads, verifies and describes them. It currently ends with an error because one file, Helpdesk, cannot be obtained.

Code: `src/eventjepa/realdata_ext.py` (`registry()` lists the logs and tasks, `load(name)` prepares one). Counts: `data/stats/eventlogs_ext_<log>.json`. Test splits were read for counts and integrity checks only.

## Files

Sizes and MD5 sums are those published by 4TU's deposit (public API, read on 2026-12-27). Every file below matched both. SHA-256 sums are in `checksums.sha256`.

| Log | Creator, year | DOI (10.4121/uuid:...) | File | Bytes | MD5 | Terms | Route |
|---|---|---|---|---|---|---|---|
| hospital_billing | F. Mannhardt, 2017 | 76c46b83-c930-4798-a1c9-4be94dfeb741 | Hospital Billing - Event Log.xes.gz | 6,615,825 | 2784619352be170e01c0a65594539972 | 4TU | copy |
| bpic2019 | B. van Dongen, 2019 | d06aff4b-79f0-45e6-8ec8-e19730c248f1 | BPI_Challenge_2019.xes | 728,558,522 | 4eb909242351193a61e1c15b9c3cc814 | CC BY 4.0 | copy, gzipped |
| bpic2015 | B. van Dongen, 2015 | a0addfda-2044-4541-a450-fdcc9fe16d17 | BPIC15_1.xes | 41,227,060 | 6c8a04d566eef571cf0aaf7b6f70310b | 4TU | copy |
| | | 63a8435a-077d-4ece-97cd-2c76d394d99c | BPIC15_2.xes | 34,423,078 | f271dc579cee2c067bf2d8d2b8b45162 | 4TU | copy |
| | | ed445cdd-27d5-4d77-a1f7-59fe7360cfbe | BPIC15_3.xes | 46,768,886 | 7fee0bd0bfb8169cb2f91f2c77d2598e | 4TU | copy |
| | | 679b11cf-47cd-459e-a6de-9ca614e25985 | BPIC15_4.xes | 36,998,010 | fac8a0d1d7ee074c2780bc75b9154c6a | 4TU | copy |
| | | b32c6fe5-f212-4286-9774-58dd53511cf8 | BPIC15_5.xes | 46,039,768 | 25fbd274fa1cd1c447bab98e22816359 | 4TU | copy |
| bpic2020_domestic | B. van Dongen, 2020 | 3f422315-ed9d-4882-891f-e180b5b4feb5 | DomesticDeclarations.xes.gz | 933,930 | 6a78c39491498363ce4788e0e8ca75ef | CC BY-NC 4.0 | archive |
| bpic2020_international | B. van Dongen, 2020 | 2bbf8f6a-fc50-48eb-aa9e-c4ea5ef7e8c5 | InternationalDeclarations.xes.gz | 1,581,144 | 1ec65e046f70bb399cc6d2c154cd615a | CC BY-NC 4.0 | copy |
| bpic2020_prepaid | B. van Dongen, 2020 | 5d2fe5e1-f91f-4a3b-ad9b-9e4126870165 | PrepaidTravelCost.xes.gz | 370,047 | b6ab8ee749e2954f09a4fef030960598 | CC BY-NC 4.0 | archive |
| bpic2020_payments | B. van Dongen, 2020 | 895b26fb-6f25-46eb-9e48-0dca26fcd030 | RequestForPayment.xes.gz | 696,896 | 2eb4dd20e70b8de4e32cc3c239bde7f2 | CC BY-NC 4.0 | archive |
| bpic2020_permits | B. van Dongen, 2020 | ea03d361-a7cd-4f5e-83d8-5fbdf0362550 | PermitLog.xes.gz | 1,938,192 | b6e9ff00d946f6ad4c91eb6fb550aee4 | CC BY-NC 4.0 | copy |
| bpic2018 | B. van Dongen, F. Borchert, 2018 | 3301445f-95e8-4ff0-98a4-901f1f204972 | BPI Challenge 2018.xes.gz | 158,270,992 | 66e54ddaa6b50d81a0166766d6f7a5d4 | CC0 | copy |
| bpic2011 | B. van Dongen, 2011 | d9769f3d-0ab0-4fb8-803b-0d1120ffcf54 | Hospital_log.xes.gz | 2,384,410 | 482adef27906fb3f0b66989798edd987 | 4TU | copy |
| helpdesk, **not obtained** | M. Polato, 2017 | 0c60edf1-6f83-4e75-9367-4c63b3e9d5bb | finale.csv | 3,271,588 | a91d74377c55be5cbdfda05dae69db30 | 4TU | none |

- **Routes.** 4TU's file host answered HTTP 504 and its site showed a maintenance page. "archive" is an Internet Archive capture of 4TU's own address. "copy" is the public GitHub repository `Gength/generalization_analysis` at commit `82d076ea`. That repository holds BPI 2019 gzipped; the size and MD5 were checked on the unpacked file. The full address used for each file is in `data/raw/routes_ext.tsv` (not committed).
- **Terms.** Licences are as stated in the deposit. "4TU" is the 4TU General Terms of Use, summarised in `README.md`: non-commercial use, cite the creators, and send 4TU the details of any publication. The logs are not redistributed here. The licence of the GitHub repository does not apply to the data.
- **Helpdesk.** Only conversions to other formats were found; they cannot be checked against the published MD5, so none was used. The downloader will fetch `finale.csv` when the host returns. There is no loader, because the file has not been seen.

## Tasks

- **next_activity:** the activity of the next event, or `<end of case>`. The label classes are those of the training cases.
- **remaining_time:** days from the last event of the prefix to the last event of the case.
- **Prefixes:** both tasks use every prefix up to the smaller of 40 and the 90th percentile of training case length.
- **Label subsets:** drawn by case. For next activity the stratum is the last activity of the case, with classes under 100 cases pooled. Without pooling a 1% subset would consist mostly of the rarest classes. Remaining time uses a plain random subset.

Outcomes, from the outcome benchmark (Teinemaa and others 2019):

| Log | Task | Positive | Cut before |
|---|---|---|---|
| hospital_billing | not_closed | `isClosed` is never true | first FIN, BILLED or DELETE |
| hospital_billing | reopened | REOPEN occurs | REOPEN |
| bpic2015 | missing_data | "send confirmation receipt" is always followed by "retrieve missing data" | first "retrieve missing data" |
| bpic2011 | tumor_marker, cea_followed, no_biopsy_until_squamous, big_resection | the rule holds | the deciding event; no cut for cea_followed |

Where this differs from the benchmark:

- **Class direction.** The benchmark's paper defines positive as "rule violated". Its Table 6 shares are met only if positive means "rule satisfied", for BPI 2015 and BPI 2011 alike. We follow the table.
- **BPI 2015.** Its Table 6 is met in all five municipalities when "send confirmation receipt" is activity `01_HOOFD_020`. Other codes have the same English name. The labelled files the benchmark used are not in its repository, so this reading is inferred from the counts.
- **Stricter cuts.** The benchmark does not cut for `not_closed` or `missing_data`. In our logs FIN records the state "Closed", and every closed BPI 2015 case with "retrieve missing data" is positive, so we cut there. This leaves a median of 2 events per case for `not_closed`.
- **BPI 2011 counts.** We have 1,143 cases where the table has 1,140 (1,124 against 1,121 for the third task, after its cut). The reason is unknown; the shares agree.

## Split

The strict temporal split of `realdata.strict_split`. Validation is the last 20% of the training period.

- **Published parameters** (Weytjens and De Weerdt 2021, and their notebook): bpic2015 as one log, bpic2019, and the prepaid, payments and permits logs. All published training, test and partial-case counts are reproduced exactly. For BPI 2015 the paper counts 5,641 cases before the split and we count 5,643, because two identifiers occur in two municipalities.
- **Domestic and international declarations.** The paper reports 6,087 and 1,440 cases after its end month. The deposited files give 10,494 and 6,444, and no case attribute we tried explains the difference. The paper drops both logs for lack of training cases. That problem does not occur with the deposited files, so we keep its end month and search the duration limit by its rule. This is our choice, not the paper's.
- **Searched limit:** hospital_billing, bpic2011, bpic2018. No outlier months were removed.
- **Not usable under this split:** bpic2018 has no training case left, and bpic2011 has 13. Cases last about a year, and BPI 2018 starts them in yearly batches. Removing up to half of the longest cases, instead of 5%, gives at most 96 and 168 training cases. `registry()` marks both `usable: False`.

## Known limits

- **BPI 2015** has the same timestamp on 51% of consecutive events, so the order of those events, and their next-activity label, is partly arbitrary. Validation has 91 next-activity classes that training lacks. Sepsis has 29% ties and BPI 2019 has 15%.
- **BPI 2019** loses most of its training pool to the strict validation rule: 84,233 cases before it, 24,381 for training and 16,847 for validation after it.
- **Small budgets.** 1% of training cases is 7 for prepaid, 4 for sepsis, 16 for international and 20 for permits.
- **Hospital Billing** has 22,475 cases without BILLED, DELETE or FIN. They carry no outcome but stay in the two process tasks, where their last event counts as the end of the case.
- **`reopened` and `missing_data`:** only cases where the event occurs are cut, so long prefixes are mostly negative.
