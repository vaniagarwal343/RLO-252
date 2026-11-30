# RLO-252
Does the search vendor you train on matter?

One small model (Qwen3-4B) was trained with reinforcement learning to
answer questions by searching, once with each of five search APIs and
twice with controls, three seeds each. All 21 trained models and the
untrained one then answered the same 252 questions with every search
tool. Results and charts: https://research.site/rlo-252

What is here: the frozen settings and code, the analysis plan fixed
before the exam, the question IDs, one row per exam answer with each
judge's verdict, and the result tables.

What is not here: question text and reference answers (the IDs point
to the public HotpotQA and MuSiQue datasets), the models' written
answers, raw search results, and the trained adapters.

To reproduce every published number from the published rows:

```
python3.11 results/reproduce.py --out repro-out
```

The repo was private while the study ran. The settings were committed
before training and the analysis plan before the exam. There is no
third-party timestamp.

## License

Code: MIT (`LICENSE`). Results (`results/`) and documents (the Markdown files, including the analysis plan):
CC BY 4.0 (`LICENSE-CC-BY-4.0.txt`).
