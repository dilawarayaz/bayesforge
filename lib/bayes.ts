// BayesForge core maths — pure functions, unit-tested in test-lib.mts

export interface MedicalResult {
  ppv: number; // P(disease | positive)
  npv: number; // P(healthy | negative)
  truePos: number; falsePos: number; trueNeg: number; falseNeg: number; // per 1000
}

/** prevalence, sensitivity, specificity as fractions 0..1 */
export function medicalTest(prevalence: number, sensitivity: number, specificity: number): MedicalResult {
  const p = clamp01(prevalence), se = clamp01(sensitivity), sp = clamp01(specificity);
  const tp = p * se, fn = p * (1 - se), fp = (1 - p) * (1 - sp), tn = (1 - p) * sp;
  return {
    ppv: tp + fp === 0 ? 0 : tp / (tp + fp),
    npv: tn + fn === 0 ? 0 : tn / (tn + fn),
    truePos: tp * 1000, falsePos: fp * 1000, trueNeg: tn * 1000, falseNeg: fn * 1000,
  };
}

export const clamp01 = (x: number) => Math.min(1, Math.max(0, x));

// ---- Beta distribution ----
function logGamma(z: number): number {
  // Lanczos approximation
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  z -= 1;
  let x = c[0];
  for (let i = 1; i < 9; i++) x += c[i] / (z + i);
  const t = z + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

export function betaPdf(x: number, a: number, b: number): number {
  if (x <= 0 || x >= 1) return 0;
  const logB = logGamma(a) + logGamma(b) - logGamma(a + b);
  return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - logB);
}

export const betaMean = (a: number, b: number) => a / (a + b);

/** CDF by numeric integration (Simpson, fine for a lab) */
export function betaCdf(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const n = 400, h = x / n;
  let s = betaPdf(1e-9, a, b) + betaPdf(x, a, b);
  for (let i = 1; i < n; i++) s += betaPdf(i * h, a, b) * (i % 2 ? 4 : 2);
  return clamp01((s * h) / 3);
}

export function betaQuantile(q: number, a: number, b: number): number {
  let lo = 0, hi = 1;
  for (let i = 0; i < 40; i++) {
    const mid = (lo + hi) / 2;
    if (betaCdf(mid, a, b) < q) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}

export interface Posterior {
  alpha: number; beta: number; mean: number; mode: number;
  ciLow: number; ciHigh: number; probAboveHalf: number;
}

/** prior Beta(priorA, priorB) + successes/failures -> posterior summary */
export function posterior(priorA: number, priorB: number, successes: number, failures: number): Posterior {
  const alpha = priorA + successes, beta = priorB + failures;
  return {
    alpha, beta,
    mean: betaMean(alpha, beta),
    mode: alpha > 1 && beta > 1 ? (alpha - 1) / (alpha + beta - 2) : betaMean(alpha, beta),
    ciLow: betaQuantile(0.025, alpha, beta),
    ciHigh: betaQuantile(0.975, alpha, beta),
    probAboveHalf: 1 - betaCdf(0.5, alpha, beta),
  };
}

// ---- Naive Bayes text classifier ----
export const tokenize = (text: string): string[] =>
  text.toLowerCase().replace(/[^a-z0-9\s']/g, " ").split(/\s+/).filter((w) => w.length > 1);

export interface NBModel {
  classes: string[];
  logPrior: Record<string, number>;
  wordCounts: Record<string, Record<string, number>>;
  totalWords: Record<string, number>;
  vocabSize: number;
}

export function trainNaiveBayes(docs: { text: string; label: string }[]): NBModel {
  const classes = [...new Set(docs.map((d) => d.label))];
  const docCounts: Record<string, number> = {};
  const wordCounts: Record<string, Record<string, number>> = {};
  const totalWords: Record<string, number> = {};
  const vocab = new Set<string>();
  for (const c of classes) { docCounts[c] = 0; wordCounts[c] = {}; totalWords[c] = 0; }
  for (const d of docs) {
    docCounts[d.label]++;
    for (const w of tokenize(d.text)) {
      vocab.add(w);
      wordCounts[d.label][w] = (wordCounts[d.label][w] || 0) + 1;
      totalWords[d.label]++;
    }
  }
  const logPrior: Record<string, number> = {};
  for (const c of classes) logPrior[c] = Math.log(docCounts[c] / docs.length);
  return { classes, logPrior, wordCounts, totalWords, vocabSize: vocab.size };
}

export interface NBResult {
  label: string;
  probabilities: Record<string, number>;
  wordEvidence: { word: string; logOdds: number }[]; // + favours first class
}

export function classify(model: NBModel, text: string): NBResult {
  const words = tokenize(text);
  const logScores: Record<string, number> = {};
  for (const c of model.classes) {
    let s = model.logPrior[c];
    for (const w of words) {
      const count = model.wordCounts[c][w] || 0;
      s += Math.log((count + 1) / (model.totalWords[c] + model.vocabSize)); // Laplace smoothing
    }
    logScores[c] = s;
  }
  const max = Math.max(...Object.values(logScores));
  const exps: Record<string, number> = {};
  let sum = 0;
  for (const c of model.classes) { exps[c] = Math.exp(logScores[c] - max); sum += exps[c]; }
  const probabilities: Record<string, number> = {};
  for (const c of model.classes) probabilities[c] = exps[c] / sum;
  const label = model.classes.reduce((a, b) => (probabilities[a] >= probabilities[b] ? a : b));
  const [c0, c1] = model.classes;
  const seen = new Set<string>();
  const wordEvidence: { word: string; logOdds: number }[] = [];
  if (c1) {
    for (const w of words) {
      if (seen.has(w)) continue;
      seen.add(w);
      const p0 = ((model.wordCounts[c0][w] || 0) + 1) / (model.totalWords[c0] + model.vocabSize);
      const p1 = ((model.wordCounts[c1][w] || 0) + 1) / (model.totalWords[c1] + model.vocabSize);
      wordEvidence.push({ word: w, logOdds: Math.log(p0 / p1) });
    }
    wordEvidence.sort((a, b) => Math.abs(b.logOdds) - Math.abs(a.logOdds));
  }
  return { label, probabilities, wordEvidence };
}

export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;
