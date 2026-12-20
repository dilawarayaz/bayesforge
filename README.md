# BayesForge — Bayesian Inference & Naive Bayes Lab

How should evidence change your mind? BayesForge makes Bayes' theorem something you can play with.

**Live demo:** https://bayesforge-dilawars-projects-825d5766.vercel.app/

## Three labs in one

1. **Medical test paradox** — A 99% accurate test says POSITIVE for a rare disease. Are you sick? Adjust prevalence (base rate), sensitivity and specificity, see P(sick | positive) and P(healthy | negative), and watch 1,000 people visualised as true/false positives and negatives.
2. **Coin & A/B posterior** — Add heads/tails (or conversions), choose a flat / skeptical / optimist prior, and watch the Beta posterior curve sharpen. Get the best estimate, a 95% credible interval, and P(true rate > 50%) — the answer a p-value never gives you. Includes a "flip 20" simulator with a secretly biased coin.
3. **Naive Bayes spam filter** — A real trainable classifier (Laplace smoothing, log-odds word evidence). Add your own spam/normal examples and classify any message with per-word evidence chips.

## Tech stack

- Next.js 14 (App Router) + React 18 + TypeScript + Tailwind CSS
- 100% client-side — no API keys, no backend, nothing uploaded
- Hand-written maths: Lanczos log-gamma, Beta PDF/CDF/quantiles, Naive Bayes with Laplace smoothing
- Unit tests for the core engine (`test-lib.mts`, 15 tests)

## Run locally

```bash
npm install
npm run dev
```

Then open http://localhost:3000.

## Why Bayes?

Prior → evidence → posterior is the loop behind spam filters, medical AI, A/B testing and robot localisation. Ignoring base rates is the most common reasoning error in medicine, law and news — this lab makes it visible.

Built by [Dilawar Ayaz](https://github.com/dilawarayaz) as part of a daily build-in-public portfolio series.
