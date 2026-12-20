import { medicalTest, posterior, betaMean, betaCdf, trainNaiveBayes, classify } from "./lib/bayes.ts";
let pass = 0, fail = 0;
const ok = (name: string, cond: boolean) => { cond ? pass++ : fail++; console.log(cond ? "PASS" : "FAIL", name); };
const near = (a: number, b: number, eps = 0.01) => Math.abs(a - b) < eps;

// Classic paradox: 1% prevalence, 99% sens, 95% spec -> PPV ~ 16.7%
const m = medicalTest(0.01, 0.99, 0.95);
ok("medical PPV ~16.7%", near(m.ppv, 0.1667, 0.005));
ok("medical NPV >99.9%", m.npv > 0.999);
ok("per-1000 sums to 1000", near(m.truePos + m.falsePos + m.trueNeg + m.falseNeg, 1000, 0.001));
ok("common disease PPV high", medicalTest(0.5, 0.99, 0.95).ppv > 0.95);

// Beta / posterior
ok("beta mean", near(betaMean(2, 2), 0.5, 1e-9));
ok("beta cdf symmetric", near(betaCdf(0.5, 5, 5), 0.5, 0.01));
const p = posterior(1, 1, 7, 3);
ok("posterior alpha/beta", p.alpha === 8 && p.beta === 4);
ok("posterior mean 8/12", near(p.mean, 8 / 12, 1e-9));
ok("CI contains mean", p.ciLow < p.mean && p.mean < p.ciHigh);
ok("P(>50%) > 80% for 7/10", p.probAboveHalf > 0.8);
const p2 = posterior(1, 1, 700, 300);
ok("more data = narrower CI", (p2.ciHigh - p2.ciLow) < (p.ciHigh - p.ciLow) / 3);

// Naive Bayes
const model = trainNaiveBayes([
  { text: "free cash prize claim now", label: "Spam" },
  { text: "win free money click", label: "Spam" },
  { text: "meeting tomorrow report", label: "Not spam" },
  { text: "lunch sunday family", label: "Not spam" },
]);
ok("classifies spam", classify(model, "free cash prize").label === "Spam");
ok("classifies ham", classify(model, "meeting report tomorrow").label === "Not spam");
const r = classify(model, "free prize");
ok("probabilities sum to 1", near(Object.values(r.probabilities).reduce((a, b) => a + b, 0), 1, 1e-9));
ok("word evidence present", r.wordEvidence.length === 2);

console.log(`\n${pass} passed, ${fail} failed`);
if (fail) process.exit(1);
