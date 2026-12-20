"use client";
import { useMemo, useState } from "react";
import { medicalTest, posterior, betaPdf, trainNaiveBayes, classify, pct } from "../lib/bayes";

const SPAM = [
  "WINNER you won a free cash prize claim now",
  "Free money click here to claim your reward",
  "Congratulations you are selected for a free gift card",
  "Earn cash fast work from home guaranteed income",
  "Limited offer buy now discount prize inside",
  "You won lottery claim your million dollars today",
  "Free free free click claim prize cash bonus",
  "Cheap loans approved instantly no credit check apply now",
];
const HAM = [
  "Meeting moved to three pm tomorrow please confirm",
  "Can you review the project report before Friday",
  "Lunch at home on Sunday bring the family",
  "The invoice for last month is attached for payment",
  "Happy birthday hope you have a wonderful day",
  "Please send the updated design files when ready",
  "Team standup notes and action items from today",
  "Your appointment is confirmed for next Monday morning",
];

function Slider({ label, value, set, min, max, step, fmt }: any) {
  return (
    <label className="block">
      <span className="flex justify-between text-sm text-slate-300"><span>{label}</span><b className="text-cyan-300">{fmt(value)}</b></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => set(+e.target.value)} className="w-full accent-cyan-400" />
    </label>
  );
}

export default function Home() {
  const [tab, setTab] = useState<"medical" | "coin" | "spam">("medical");
  // medical
  const [prev, setPrev] = useState(1); // %
  const [sens, setSens] = useState(99);
  const [spec, setSpec] = useState(95);
  const med = useMemo(() => medicalTest(prev / 100, sens / 100, spec / 100), [prev, sens, spec]);
  const grid = useMemo(() => {
    const cells: string[] = [];
    const push = (n: number, cls: string) => { for (let i = 0; i < Math.round(n); i++) cells.push(cls); };
    push(med.truePos, "bg-rose-400"); push(med.falseNeg, "bg-amber-300");
    push(med.falsePos, "bg-violet-400"); push(med.trueNeg, "bg-slate-700");
    return cells.slice(0, 1000);
  }, [med]);

  // coin / A-B
  const [heads, setHeads] = useState(7);
  const [tails, setTails] = useState(3);
  const [prior, setPrior] = useState<"flat" | "skeptical" | "optimist">("flat");
  const priorAB = prior === "flat" ? [1, 1] : prior === "skeptical" ? [20, 20] : [8, 2];
  const post = useMemo(() => posterior(priorAB[0], priorAB[1], heads, tails), [prior, heads, tails]);
  const curve = useMemo(() => {
    const pts: string[] = [];
    let maxY = 0.0001;
    const ys: number[] = [];
    for (let i = 0; i <= 100; i++) { const y = betaPdf(i / 100, post.alpha, post.beta); ys.push(y); maxY = Math.max(maxY, y); }
    ys.forEach((y, i) => pts.push(`${(i / 100) * 560},${150 - (y / maxY) * 135}`));
    return { line: pts.join(" "), area: `0,150 ${pts.join(" ")} 560,150` };
  }, [post]);

  // spam
  const [extraSpam, setExtraSpam] = useState("");
  const [extraHam, setExtraHam] = useState("");
  const [testMsg, setTestMsg] = useState("Congratulations! You won a free cash prize, click to claim now");
  const model = useMemo(() => trainNaiveBayes([
    ...SPAM.map((text) => ({ text, label: "Spam" })),
    ...HAM.map((text) => ({ text, label: "Not spam" })),
    ...(extraSpam.trim() ? [{ text: extraSpam, label: "Spam" }] : []),
    ...(extraHam.trim() ? [{ text: extraHam, label: "Not spam" }] : []),
  ]), [extraSpam, extraHam]);
  const verdict = useMemo(() => classify(model, testMsg), [model, testMsg]);

  const [copied, setCopied] = useState("");
  const copy = (label: string, text: string) => { navigator.clipboard?.writeText(text); setCopied(label); setTimeout(() => setCopied(""), 1600); };

  return (
    <main className="mx-auto max-w-6xl px-4 py-10">
      <header className="text-center">
        <p className="text-xs font-bold tracking-[0.3em] text-cyan-300">BAYESIAN INFERENCE LAB</p>
        <h1 className="mt-2 text-5xl font-black">Bayes<span className="text-cyan-400">Forge</span></h1>
        <p className="mx-auto mt-3 max-w-2xl text-slate-300">How should evidence change your mind? Solve the medical-test paradox, watch a belief sharpen with every coin flip, and train a real Naive Bayes spam filter — the maths behind modern AI, live in your browser.</p>
        <p className="mt-4 inline-block rounded-full border border-cyan-400/40 bg-cyan-400/10 px-4 py-1.5 font-mono text-sm text-cyan-200">P(A|B) = P(B|A) · P(A) / P(B)</p>
      </header>

      <nav className="mt-8 flex flex-wrap justify-center gap-2">
        {([["medical", "🩺 Medical test paradox"], ["coin", "🪙 Coin & A/B posterior"], ["spam", "📧 Naive Bayes spam filter"]] as const).map(([k, label]) => (
          <button key={k} onClick={() => setTab(k)} className={`rounded-full px-5 py-2.5 text-sm font-semibold transition ${tab === k ? "bg-cyan-400 text-slate-950" : "bg-slate-800 text-slate-200 hover:bg-slate-700"}`}>{label}</button>
        ))}
      </nav>

      {tab === "medical" && (
        <section className="mt-8 grid gap-6 lg:grid-cols-2">
          <div className="rounded-3xl border border-slate-800 bg-slate-900/70 p-6">
            <h2 className="text-xl font-bold">A 99% accurate test says POSITIVE. Are you sick?</h2>
            <p className="mt-2 text-sm text-slate-400">Most people — including many doctors — get this wrong. The missing ingredient is the <b className="text-slate-200">base rate</b>: how rare the disease is.</p>
            <div className="mt-6 space-y-5">
              <Slider label="Disease prevalence (base rate)" value={prev} set={setPrev} min={0.1} max={50} step={0.1} fmt={(v: number) => `${v.toFixed(1)}%`} />
              <Slider label="Sensitivity — catches the sick" value={sens} set={setSens} min={50} max={100} step={0.5} fmt={(v: number) => `${v}%`} />
              <Slider label="Specificity — clears the healthy" value={spec} set={setSpec} min={50} max={100} step={0.5} fmt={(v: number) => `${v}%`} />
            </div>
            <div className="mt-6 grid grid-cols-2 gap-3 text-center">
              <div className="rounded-2xl bg-rose-400/10 p-4"><p className="text-3xl font-black text-rose-300">{pct(med.ppv)}</p><p className="mt-1 text-xs text-slate-300">P(sick | positive test)</p></div>
              <div className="rounded-2xl bg-emerald-400/10 p-4"><p className="text-3xl font-black text-emerald-300">{pct(med.npv, 2)}</p><p className="mt-1 text-xs text-slate-300">P(healthy | negative test)</p></div>
            </div>
            <p className="mt-4 rounded-xl bg-slate-800/70 p-3 text-sm text-slate-300">
              {med.ppv < 0.5
                ? <>⚠️ Even with a positive result, you are <b>more likely healthy than sick</b> — false positives from the huge healthy group outnumber true positives. That is Bayes' theorem in action.</>
                : <>With this base rate, a positive result really does mean you are probably sick. Try lowering prevalence to 1% and watch the answer flip.</>}
            </p>
            <button onClick={() => copy("med", `BayesForge: prevalence ${prev}%, sensitivity ${sens}%, specificity ${spec}% → P(sick|positive) = ${pct(med.ppv)}`)} className="mt-4 rounded-full bg-slate-800 px-4 py-2 text-sm hover:bg-slate-700">{copied === "med" ? "Copied ✓" : "Copy result"}</button>
          </div>
          <div className="rounded-3xl border border-slate-800 bg-slate-900/70 p-6">
            <h3 className="font-bold">1,000 people, visualised</h3>
            <div className="mt-4 grid grid-cols-[repeat(40,1fr)] gap-[2px]">
              {grid.map((cls, i) => <span key={i} className={`aspect-square rounded-[2px] ${cls}`} />)}
            </div>
            <ul className="mt-4 space-y-1.5 text-sm text-slate-300">
              <li><span className="mr-2 inline-block h-3 w-3 rounded bg-rose-400" />True positive — sick, caught: <b>{med.truePos.toFixed(1)}</b></li>
              <li><span className="mr-2 inline-block h-3 w-3 rounded bg-violet-400" />False positive — healthy, alarmed: <b>{med.falsePos.toFixed(1)}</b></li>
              <li><span className="mr-2 inline-block h-3 w-3 rounded bg-amber-300" />False negative — sick, missed: <b>{med.falseNeg.toFixed(1)}</b></li>
              <li><span className="mr-2 inline-block h-3 w-3 rounded bg-slate-700" />True negative — healthy, cleared: <b>{med.trueNeg.toFixed(1)}</b></li>
            </ul>
          </div>
        </section>
      )}

      {tab === "coin" && (
        <section className="mt-8 grid gap-6 lg:grid-cols-2">
          <div className="rounded-3xl border border-slate-800 bg-slate-900/70 p-6">
            <h2 className="text-xl font-bold">Is this coin biased? Is variant B really better?</h2>
            <p className="mt-2 text-sm text-slate-400">Same maths for coin flips and A/B test conversions. Every observation updates your belief — the <b className="text-slate-200">posterior</b> — and the curve sharpens as evidence grows.</p>
            <div className="mt-5 flex flex-wrap gap-2">
              {(["flat", "skeptical", "optimist"] as const).map((p) => (
                <button key={p} onClick={() => setPrior(p)} className={`rounded-full px-4 py-2 text-sm font-semibold ${prior === p ? "bg-cyan-400 text-slate-950" : "bg-slate-800 hover:bg-slate-700"}`}>
                  {p === "flat" ? "Flat prior (know nothing)" : p === "skeptical" ? "Skeptical prior (probably 50%)" : "Optimist prior (probably high)"}
                </button>
              ))}
            </div>
            <div className="mt-6 grid grid-cols-2 gap-4">
              <div className="rounded-2xl bg-slate-800/70 p-4 text-center">
                <p className="text-sm text-slate-300">Heads / conversions</p>
                <p className="my-2 text-4xl font-black text-cyan-300">{heads}</p>
                <div className="flex justify-center gap-2">
                  <button onClick={() => setHeads(Math.max(0, heads - 1))} className="rounded-lg bg-slate-700 px-3 py-1">−</button>
                  <button onClick={() => setHeads(heads + 1)} className="rounded-lg bg-cyan-400 px-3 py-1 font-bold text-slate-950">+1</button>
                  <button onClick={() => setHeads(heads + 10)} className="rounded-lg bg-slate-700 px-3 py-1">+10</button>
                </div>
              </div>
              <div className="rounded-2xl bg-slate-800/70 p-4 text-center">
                <p className="text-sm text-slate-300">Tails / no conversion</p>
                <p className="my-2 text-4xl font-black text-violet-300">{tails}</p>
                <div className="flex justify-center gap-2">
                  <button onClick={() => setTails(Math.max(0, tails - 1))} className="rounded-lg bg-slate-700 px-3 py-1">−</button>
                  <button onClick={() => setTails(tails + 1)} className="rounded-lg bg-violet-400 px-3 py-1 font-bold text-slate-950">+1</button>
                  <button onClick={() => setTails(tails + 10)} className="rounded-lg bg-slate-700 px-3 py-1">+10</button>
                </div>
              </div>
            </div>
            <div className="mt-4 flex gap-2">
              <button onClick={() => { let h = 0; for (let i = 0; i < 20; i++) if (Math.random() < 0.65) h++; setHeads(heads + h); setTails(tails + 20 - h); }} className="rounded-full bg-slate-800 px-4 py-2 text-sm hover:bg-slate-700">🎲 Flip 20 (secretly 65% heads)</button>
              <button onClick={() => { setHeads(0); setTails(0); }} className="rounded-full bg-slate-800 px-4 py-2 text-sm hover:bg-slate-700">Reset data</button>
            </div>
          </div>
          <div className="rounded-3xl border border-slate-800 bg-slate-900/70 p-6">
            <h3 className="font-bold">Posterior belief: Beta({post.alpha}, {post.beta})</h3>
            <svg viewBox="0 0 560 165" className="mt-3 w-full">
              <polygon points={curve.area} fill="rgba(34,211,238,0.18)" />
              <polyline points={curve.line} fill="none" stroke="#22d3ee" strokeWidth="2.5" />
              <line x1={post.mean * 560} y1="8" x2={post.mean * 560} y2="150" stroke="#f472b6" strokeDasharray="4 4" />
              <line x1="280" y1="8" x2="280" y2="150" stroke="#475569" strokeDasharray="2 5" />
              <text x="280" y="163" fill="#94a3b8" fontSize="11" textAnchor="middle">50%</text>
              <text x={post.mean * 560} y="163" fill="#f472b6" fontSize="11" textAnchor="middle">mean {pct(post.mean, 0)}</text>
            </svg>
            <div className="mt-3 grid grid-cols-3 gap-3 text-center">
              <div className="rounded-2xl bg-slate-800/70 p-3"><p className="text-2xl font-black text-cyan-300">{pct(post.mean)}</p><p className="text-xs text-slate-400">best estimate</p></div>
              <div className="rounded-2xl bg-slate-800/70 p-3"><p className="text-lg font-black">{pct(post.ciLow, 0)}–{pct(post.ciHigh, 0)}</p><p className="text-xs text-slate-400">95% credible interval</p></div>
              <div className="rounded-2xl bg-slate-800/70 p-3"><p className="text-2xl font-black text-pink-300">{pct(post.probAboveHalf, 0)}</p><p className="text-xs text-slate-400">P(true rate &gt; 50%)</p></div>
            </div>
            <p className="mt-4 text-sm text-slate-400">Unlike a p-value, this answers the question you actually care about: <i>given the data, how probable is each true rate?</i> Add more flips and watch uncertainty shrink.</p>
          </div>
        </section>
      )}

      {tab === "spam" && (
        <section className="mt-8 grid gap-6 lg:grid-cols-2">
          <div className="rounded-3xl border border-slate-800 bg-slate-900/70 p-6">
            <h2 className="text-xl font-bold">Train a Naive Bayes spam filter</h2>
            <p className="mt-2 text-sm text-slate-400">Pre-trained on {SPAM.length} spam + {HAM.length} normal messages ({model.vocabSize} words learned). Add your own examples, then test any message. This exact algorithm powered the first great spam filters.</p>
            <label className="mt-5 block text-sm text-slate-300">Add a spam example
              <input value={extraSpam} onChange={(e) => setExtraSpam(e.target.value)} placeholder="e.g. free bitcoin giveaway send now" className="mt-1 w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-slate-100 outline-none focus:border-rose-400" />
            </label>
            <label className="mt-4 block text-sm text-slate-300">Add a normal example
              <input value={extraHam} onChange={(e) => setExtraHam(e.target.value)} placeholder="e.g. project deadline moved to Monday" className="mt-1 w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-slate-100 outline-none focus:border-emerald-400" />
            </label>
            <label className="mt-5 block text-sm font-semibold text-slate-200">Message to classify
              <textarea value={testMsg} onChange={(e) => setTestMsg(e.target.value)} rows={3} className="mt-1 w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 font-normal text-slate-100 outline-none focus:border-cyan-400" />
            </label>
            <div className="mt-3 flex flex-wrap gap-2">
              {["Meeting tomorrow, please bring the report", "WIN free cash prize claim your bonus now", "Lunch on Sunday with family?"].map((m) => (
                <button key={m} onClick={() => setTestMsg(m)} className="rounded-full bg-slate-800 px-3 py-1.5 text-xs hover:bg-slate-700">{m}</button>
              ))}
            </div>
          </div>
          <div className="rounded-3xl border border-slate-800 bg-slate-900/70 p-6">
            <p className={`text-center text-3xl font-black ${verdict.label === "Spam" ? "text-rose-300" : "text-emerald-300"}`}>{verdict.label === "Spam" ? "🚫 SPAM" : "✅ NOT SPAM"}</p>
            <div className="mt-5 space-y-3">
              {model.classes.map((c) => (
                <div key={c}>
                  <div className="flex justify-between text-sm"><span>{c}</span><b>{pct(verdict.probabilities[c] || 0)}</b></div>
                  <div className="mt-1 h-3 overflow-hidden rounded-full bg-slate-800">
                    <div className={`h-full rounded-full transition-all ${c === "Spam" ? "bg-rose-400" : "bg-emerald-400"}`} style={{ width: `${(verdict.probabilities[c] || 0) * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
            <h3 className="mt-6 font-bold">Word evidence</h3>
            <p className="text-xs text-slate-400">Each word votes with its log-odds. Positive pushes toward spam, negative toward normal.</p>
            <div className="mt-3 flex flex-wrap gap-2">
              {verdict.wordEvidence.slice(0, 14).map((w) => (
                <span key={w.word} className={`rounded-full px-3 py-1 text-xs font-semibold ${w.logOdds > 0.15 ? "bg-rose-400/15 text-rose-200" : w.logOdds < -0.15 ? "bg-emerald-400/15 text-emerald-200" : "bg-slate-800 text-slate-300"}`}>
                  {w.word} {w.logOdds >= 0 ? "+" : ""}{w.logOdds.toFixed(2)}
                </span>
              ))}
              {verdict.wordEvidence.length === 0 && <span className="text-sm text-slate-400">Type a message to see evidence.</span>}
            </div>
          </div>
        </section>
      )}

      <section className="mt-10 grid gap-4 md:grid-cols-3">
        {[["Prior → Posterior", "Start with a belief, multiply by evidence, normalise. That one loop powers spam filters, medical AI, A/B testing and robot localisation."],
          ["Base rates matter", "Rare events stay rare even after a positive test. Ignoring the prior is the most common reasoning error in medicine, law and news."],
          ["'Naive' but powerful", "Naive Bayes pretends words are independent — false, yet it classifies text brilliantly with almost no data or compute."]].map(([t, d]) => (
          <article key={t} className="rounded-3xl border border-slate-800 bg-slate-900/60 p-5"><h3 className="font-bold text-cyan-200">{t}</h3><p className="mt-2 text-sm text-slate-400">{d}</p></article>
        ))}
      </section>
      <footer className="mt-10 text-center text-sm text-slate-500">BayesForge · Next.js + TypeScript + Tailwind · 100% client-side, no API keys, nothing uploaded · Built by Dilawar Ayaz</footer>
    </main>
  );
}
