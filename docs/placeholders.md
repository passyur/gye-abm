# What published sources say about the main placeholders

Written 2026-12-10 to help choose real values. **Nothing here has been adopted:** every value in
`configs/` is still the placeholder. "Read" means I read the passage in the source itself;
"summary" means I only saw a search summary or an abstract, so open the source before citing it.

**Update, 2026-12-11.** Teton County was chosen. What it has for these settings is in
[teton_county.md](teton_county.md), as separate setups; the defaults still haven't changed.

## The short version

1. **The insurance discount we test (30%) is far above what insurers give.** In California, which
   requires discounts, doing *all* the property-level work earns 5.65% on average.
2. **Our warnings probably reach too many people.** Each of three warning levels reaches 75–85% of
   residents, so where all three go out at least 98% hear one. Surveys after two fast fires found 17%
   and 65%, which is 0.06 and 0.30 per level. A follow-up varied it: [reach plan](../analysis/plan_reach.md).
3. **The $1M per person caught is a claim about how often being caught kills.** Against the US
   government's $14.2M per life, it means about 7%.
4. **There is a real household survey inside the region:** Teton County, Wyoming, 2021.

## Values

| Placeholder | Now | What sources say | Status |
|---|---|---|---|
| `reward.harm_per_person` | $1M per person caught in place or on the road | US DOT value of a statistical life: $14.2M, 2025 base year [1]. The model counts people *caught*, not killed, so the right number is $14.2M x the chance that being caught is fatal, plus injuries. $1M implies 7%. The sweep's $0.3M–10M spans 2–70% | summary |
| `warnings.reach` (per warning level, three levels) | homeowners 0.85, renters 0.75, second homes 0.80, tourists 0.40. Share hearing at least one, if all are issued: 99.7%, 98%, 99%, 78% | Gatlinburg 2016 (n = 323): 17.0% recalled an official or mandatory evacuation warning before leaving; 22.6% any warning before the fire reached the county [2]. Marshall 2021 (n = 191, in or next to the warned zones): 65% were notified by officials, 56% told by someone they knew [3] | read |
| tourists' reach | 0.40 | No figure found. About 14,000 residents and tourists were evacuated from the Gatlinburg area, but the survey went to local addresses. **This helps decide a result:** in a sweep, tourist alerts were the best policy where up to 83% hear at least one warning, and not from 88% up (default: 78%; [follow-up](../analysis/plan_tourists.md)). With Teton County's smaller number of tourists they are not first at 78% either ([Teton follow-up](../analysis/plan_teton.md)) | gap |
| `policy.insurance.discount` | 30% | California, weighted by market share: 5.65% for every property-level action (insurers range 4.2–24.5%), about $98 a year; 13.15% with community programs too (9.4–31.5%), about $216. Clearing the first 5 feet alone: 0.84%, $14 [4]. Montana has allowed discounts since 2025 but does not require them [5] | read |
| `insurer.base_premium` | $1,800 at zero risk | Montana, typical owner, $350,000 replacement value: $2,638 in 2024, up 10% since 2021 [6] | read |
| share of owners insured | homeowners 80%, second homes 85% | 9% of Montana homeowners had no insurance in 2021 [6] | read |
| `costs.harden` | $25,000 | Two-story, 2,000 sq ft home, northern California, 2023 prices: $23,000–40,000 for a full basic retrofit, $60,000 to over $100,000 for the best. Vents, deck flashing, gutter guards and gravel mulch: $10,000–15,000 [7] | read |
| `costs.ds_basic`, `ds_full` | $3,000, $10,000 | California's state program: about $11,300 per home on average for defensible space [8]. That is a contractor doing the job; people doing it themselves pay much less | summary |
| `fire.ds_factor` | basic 0.55, full 0.30 (45% and 70% less spread into the home) | Five California fires, modelled: clearing the first 5 feet cut losses 17%; hardening plus defensible space, up to 52%. Spacing between buildings mattered most [9]. Our values look optimistic, though "less spread" and "fewer homes lost" are not the same measure | summary |
| warning and alert `program_cost` | $0 | Notification contracts: $6,250 in the first year for Big Horn County, Montana; about $43,000 a year for a Montana city [10]. Small per household, far below the M8 break-even figures ($1,100–2,300 per household-year). Staff time and geofencing not included | summary |
| people who evacuate | an outcome, not an input | Gatlinburg: 86.7% (n = 323) [2]. Kincade 2019: about 80% in a survey but 46% in phone GPS data [11]. **Surveys probably overstate evacuation,** which matters for any model fitted to one | read; summary |

## Candidate communities

| | For | Against |
|---|---|---|
| **Teton County / Jackson, WY** | Has the 2021 household survey paired with professional assessments of 725 properties [12]. 89% of those were rated high risk or worse, but only 41% of residents rated their own that high; 74% thought they had 30 ft of defensible space, 40% did | Much larger than the model's small world (10,760 people in the town alone in 2020) [13] |
| **West Yellowstone, MT** | Closest to the model's "gateway town": 1,272 people in 2020, tourism economy, about 42% of homes vacant, many held as second homes [13] | No wildfire survey found. The town is so small that census estimates have large errors |
| **Gardiner, MT** | Park entrance, 833 people in 2020 [13] | No survey found; very small |

**Chosen: Teton County**, because it is the only one with survey data. The report has since been read: it
covers owners in five forest-edge neighborhoods and almost no renters, and gives percentages only. So the
fitting path in [survey.md](survey.md) still can't run; that needs household-level answers from the
authors.

## Still missing

- Anything on **tourists**: whether warnings reach them, and how long they take to leave.
- **How long residents wait** after a warning, in minutes. A paper on the Marshall Fire covers it, but
  would not load (Massey University repository).
- Census housing figures by town: the Census service now needs a free key.

## Sources

1. [US DOT, value of a statistical life](https://www.transportation.gov/office-policy/transportation-policy/revised-departmental-guidance-on-valuation-of-a-statistical-life-in-economic-analysis)
2. [NIST Technical Note 2103](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2103.pdf), sections 2, 3.3 and 3.6. 9.2% response to the mailed invitation, plus Facebook recruits, two years after the fire
3. [Forrister et al. 2022](https://hazards.colorado.edu/quick-response-report/survey-of-evacuation-behavior-in-the-2021-marshall-fire-colorado), online panel and social media
4. [Ludington, Liao and Walls 2025, RFF Working Paper 25-30](https://media.rff.org/documents/WP_25-30.pdf), Tables 3 and 4 (insurers that discount the whole premium)
5. [Montana legislature, HJ 61 background paper, March 2026](https://archive.legmt.gov/content/Committees/Interim/2025-2026/EAIC/March_10_2026/HJ61_Hazard_Mitigation_Insurance_Discounts_Background.pdf)
6. [Consumer Federation of America, testimony on Montana, January 2026](https://archive.legmt.gov/content/Committees/Interim/2025-2026/EAIC/January_20_2026/HJ61_CFA_MTHomeownersInsurance.pdf)
7. [Headwaters Economics 2024, Retrofitting a Home for Wildfire Resistance](https://headwaterseconomics.org/wp-content/uploads/2024/06/Wildfire_Retrofit_Report_20240624.pdf)
8. [California Wildfire Mitigation Program status report, September 2025](https://www.caloes.ca.gov/wp-content/uploads/CWMP/California-Wildfire-Mitigation-Program-Authority-Status-Report-09.2025.pdf)
9. [Nature Communications 2025, five California fires](https://pmc.ncbi.nlm.nih.gov/articles/PMC12394485)
10. [Big Horn County](https://cpo.soar.com/articles/7662760/Big-Horn-County/Montana/Big-Horn-County-commissioners-approve-Everbridge-emergency-notification-contract-with-6250-first-year-fee); the city contract came from the same search and I did not trace it further
11. [Slides from the Kincade GPS study's group](https://hazards.colorado.edu/uploads/poster_session/Sun_2024NHWPoster.pdf) and [Zhao et al. 2022](https://ui.adsabs.harvard.edu/abs/2022TRPD..10703277Z)
12. [Living with wildfire in Teton County, Wyoming: 2021 data report, RMRS-RN-93](https://www.usgs.gov/publications/living-wildfire-teton-county-wyoming-2021-data-report) and the [county summary](https://gacc.nifc.gov/gbcc/dispatch/wy-tdc/home/sites/default/files/site-files/wildfire%20risk.pdf)
13. Populations: 2020 census, from a search summary. West Yellowstone vacancy: 2020-2024 census estimates and the [town's housing needs assessment](https://www.townofwestyellowstone.com/wp-content/uploads/2026/03/West-Yellowstone-Business-and-Workforce-HNA.pdf), which warns the vacancy figure is uncertain (summary)
