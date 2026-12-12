# Checkout A/B Test Decision Memo — Nesavu Handlooms

**To:** Mr. Senthil Kumar, Owner, Nesavu Handlooms  
**From:** Trainee Data Scientist  
**Subject:** August 2025 One-Page Checkout Experiment Results & Rollout Recommendation  

## 1. Question
Did replacing our existing multi-step checkout (Group A) with the new one-page checkout (Group B) increase the share of website visitors who complete an order and generate higher revenue per visitor?

## 2. Was the test fair and big enough?
Yes. Before the test, we calculated that we needed **10,317 visitors per group** to reliably detect a 0.8-percentage-point lift from a 4.0% baseline (at 80% power and 5% significance). Over 4 weeks, we collected **12,018 visitors in Group A** and **11,982 visitors in Group B**, exceeding our target sample size. A Sample Ratio Mismatch (SRM) check gave a p-value of **0.8162** (well above the 0.01 failure threshold), confirming that traffic was split fairly 50/50 without technical bias.

## 3. Results

| Metric | Old Checkout (A) | One-Page Checkout (B) | Difference (B - A) | Statistical Evidence |
| :--- | :--- | :--- | :--- | :--- |
| Visitors | 12,018 | 11,982 | -36 | SRM p = 0.8162 (Fair split) |
| Conversion Rate | 3.88% | 4.63% | +0.75 percentage points | 95% CI: +0.24 to +1.27 pts; z = 2.896, p = 0.0038 |
| Revenue per User | Rs 78.45 | Rs 81.56 | +Rs 3.11 | Welch t-test p = 0.5886 (Not statistically significant) |

## 4. Segments
Breaking down conversion by device shows where the improvement came from:
* **Android (14,226 users):** Conversion rose from **3.43% to 4.70%** (+1.26 pts), remaining highly significant even after Bonferroni correction for 3 tests (**p = 0.0003**).
* **Desktop (6,003 users):** Conversion rose from **4.46% to 5.29%** (+0.83 pts), though this gain is not statistically significant (**Bonferroni p = 0.4029**).
* **iOS (3,771 users):** Conversion dipped from **4.63% to 3.31%** (-1.32 pts, unadjusted p = 0.0384). However, because we checked 3 separate device segments, a single unadjusted p-value below 0.05 can happen by chance. After applying the Bonferroni correction, the iOS p-value is **0.1152**, meaning the apparent dip is not statistically reliable on its own.

## 5. Recommendation
**Roll out the one-page checkout to all users, while conducting a quick QA audit on iOS Safari and Desktop.** Overall conversion improved significantly by +0.75 percentage points (a ~19% relative lift), driven strongly by our largest customer base on Android. Although revenue per user increased by only Rs 3.11 (p = 0.5886) because new buyers placed slightly smaller orders on average, capturing more completed orders is a clear win. We should inspect iOS and Desktop checkout rendering to ensure no minor layout friction exists, and monitor Average Order Value (AOV) and return rates over the next month.

## 6. Limits
* **4-Week Non-Festival Window:** The test ran in August 2025; shopper behavior and basket sizes during peak festival weeks (such as Pongal or Deepavali) may differ.
* **Lower Sub-Segment Power:** While the overall sample was well-powered, smaller segments like iOS (~1,900 users per group) have wider margins of error.
* **Short-Term Order Focus:** The experiment measured immediate checkout conversion and order revenue, not repeat purchases, cancellations, or post-delivery returns.