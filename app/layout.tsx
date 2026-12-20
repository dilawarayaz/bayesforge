import type { Metadata } from "next";
import "./globals.css";
export const metadata: Metadata = {
  title: "BayesForge — Bayesian Inference & Naive Bayes Lab",
  description: "Update beliefs with evidence: solve the medical-test paradox, watch a Beta posterior sharpen with every coin flip or A/B conversion, and train a Naive Bayes spam classifier — all in your browser.",
};
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (<html lang="en"><body className="bg-[#070b18] text-slate-100 antialiased">{children}</body></html>);
}
