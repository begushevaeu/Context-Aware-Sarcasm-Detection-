# Step 1 EDA Summary

Dataset source: Kaggle `danofer/sarcasm`, SARC Reddit sarcasm dataset.

## Dataset Shape

- Rows: 1,010,826
- Original columns: 10
- Duplicate rows: 28
- Missing comments: 55

## Class Balance

- label 0: 505,413 comments
- label 1: 505,413 comments

## Text Length

- Average comment length: 56.69 characters
- Average comment word count: 10.46 words
- Average parent comment length: 133.35 characters
- Average parent comment word count: 24.39 words

## Subreddits and Words

- Largest subreddits: AskReddit, politics, worldnews, leagueoflegends, pcmasterrace, funny, news, pics, todayilearned, nfl
- Top frequent words after English stopword removal: just, like, it's, yeah, don't, people, i'm, that's, know, think

## Stratified Splits

- train: 808,616 rows (0.5000 label 0, 0.5000 label 1)
- validation: 101,077 rows (0.5000 label 0, 0.5000 label 1)
- test: 101,078 rows (0.5000 label 0, 0.5000 label 1)

Figures are saved in `reports/figures/`; machine-readable tables are saved in `reports/tables/`.
