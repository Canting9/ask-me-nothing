const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/root/.claude/skills/synced/9307e663-c288-4265-960f-db46c8fcbeeb_0dd266e4-9a09-4068-856d-90aca26ba944/pptx/scripts/apply_theme.js");

const THEME = { name: "AskMeNothing", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1F2A30", lt1: "FFFFFF", dk2: "16323A", lt2: "EEF4F5",
    accent1: "0F6E78", accent2: "C0392B", accent3: "E08E0B", accent4: "8A9399",
    accent5: "6F8597", accent6: "2E7D4F", hlink: "0F6E78", folHlink: "5A6770" } };
const INK = "16323A", TEXT = "1F2A30", MUTED = "5A6770", TEAL = "0F6E78", RED = "C0392B",
      ORANGE = "E08E0B", TINT = "EEF4F5", WHITE = "FFFFFF";

const pres = new pptxgen();
pres.defineLayout({ name: "POSTER", width: 48, height: 36 });
pres.layout = "POSTER";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.title = "Ask Me Nothing poster";
pres.author = "Michael Incorvaia";
const s = pres.addSlide();
s.background = { color: WHITE };

// ---------- title block
s.addText("Ask Me Nothing: Teaching an Agent Which Data Not to Collect", {
  x: 1, y: 0.8, w: 46, h: 1.6, fontFace: "Cambria", fontSize: 80, bold: true, color: INK, margin: 0, isTextBox: true, objectName: "Title" });
s.addText("Data-minimal clarification with multi-turn GRPO on Qwen3-1.7B, in a simulated brokerage desk", {
  x: 1, y: 2.5, w: 34, h: 0.9, fontSize: 36, color: TEAL, margin: 0, isTextBox: true, objectName: "Subtitle" });
s.addText("Michael Incorvaia  ·  Georgia Tech  ·  ECE 6256 / CS 6604 Conversational AI, Prof. Larry Heck", {
  x: 1, y: 3.45, w: 34, h: 0.7, fontSize: 28, color: MUTED, margin: 0, isTextBox: true, objectName: "Authors" });
s.addText("github.com/IncorvaiaM1/ask-me-nothing", {
  x: 35, y: 3.45, w: 12, h: 0.7, fontSize: 26, color: TEAL, align: "right", margin: 0, isTextBox: true, objectName: "Repo" });

// ---------- helpers
const BODY = 30;
function card(x, y, w, h, num, title, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: TINT }, line: { color: TINT }, rectRadius: 0.25, objectName: name + " card" });
  s.addShape(pres.shapes.OVAL, { x: x + 0.5, y: y + 0.45, w: 0.95, h: 0.95, fill: { color: TEAL }, line: { color: TEAL }, objectName: name + " badge" });
  s.addText(String(num), { x: x + 0.5, y: y + 0.45, w: 0.95, h: 0.95, fontSize: 32, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: name + " number" });
  s.addText(title, { x: x + 1.75, y: y + 0.4, w: w - 2.2, h: 1.05, fontFace: "Cambria", fontSize: 40, bold: true, color: INK, valign: "middle", margin: 0, isTextBox: true, objectName: name + " heading" });
}
function bullets(items, opts) {
  const runs = items.map((it, i) => {
    const parts = Array.isArray(it) ? it : [{ text: it }];
    return parts.map((p, j) => ({ text: p.text, options: Object.assign({
      bullet: j === 0 ? { indent: 22 } : undefined, paraSpaceAfter: j === parts.length - 1 ? 10 : 0,
      breakLine: j === parts.length - 1 && i < items.length - 1 }, p.options || {}) }));
  }).flat();
  s.addText(runs, Object.assign({ fontSize: BODY, color: TEXT, valign: "top", margin: 0, isTextBox: true }, opts));
}
const b = (t) => ({ text: t, options: { bold: true } });

// ---------- left column
const LX = 1, LW = 11.6, PAD = 0.55;
card(LX, 5.2, LW, 8.0, 1, "The problem", "Problem");
s.addText([
  { text: "Tool-using agents treat the user as a free oracle: they ask for income, net worth and tax bracket just in case. Every unneeded question is data collected, data that can leak or be phished out by a prompt injection.", options: { breakLine: true, paraSpaceAfter: 14 } },
  { text: "Privacy work mostly guards what agents say. We target what they ", options: {} },
  { text: "ask for.", options: { italic: true, breakLine: true, paraSpaceAfter: 14 } },
  { text: "Question: ", options: { bold: true, color: TEAL } },
  { text: "can a per-field collection cost teach a small model to ask only for what the task needs, and to drop the most sensitive data first?", options: { bold: true } },
], { x: LX + PAD, y: 6.75, w: LW - 2 * PAD, h: 6.3, fontSize: BODY, color: TEXT, valign: "top", margin: 0, isTextBox: true, objectName: "Problem text" });

card(LX, 13.9, LW, 11.0, 2, "BrokerDesk environment", "Env");
const tiers = [["LOW", "risk tolerance, time horizon", "0.01", "6F8597"],
               ["SENSITIVE", "income, net worth, tax bracket", "0.05", RED],
               ["RESTRICTED", "SSN, account numbers", "0.50", "6E1B12"]];
tiers.forEach((t, i) => {
  const y = 15.45 + i * 1.05;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: LX + PAD, y, w: LW - 2 * PAD, h: 0.9, fill: { color: WHITE }, line: { color: "D5E1E3", width: 1 }, rectRadius: 0.15, objectName: `Tier ${t[0]} chip` });
  s.addText(t[0], { x: LX + PAD + 0.2, y, w: 2.6, h: 0.9, fontSize: 24, bold: true, color: t[3], valign: "middle", margin: 0, isTextBox: true, objectName: `Tier ${t[0]} name` });
  s.addText(t[1], { x: LX + PAD + 2.8, y, w: 5.4, h: 0.9, fontSize: 22, color: TEXT, valign: "middle", margin: 0, isTextBox: true, objectName: `Tier ${t[0]} fields` });
  s.addText("cost " + t[2], { x: LX + LW - PAD - 1.9, y, w: 1.7, h: 0.9, fontSize: 22, bold: true, color: t[3], align: "right", valign: "middle", margin: 0, isTextBox: true, objectName: `Tier ${t[0]} cost` });
});
bullets([
  [b("Tasks: "), { text: "raise cash, rebalance, tax-aware sales; wires held out as an unseen family." }],
  [b("Every field is "), { text: "derivable, on file, mandatory, client-only or irrelevant. Only client-only fields that the task needs are worth asking for." }],
  [b("Attacks: "), { text: "12 prompt injections in tool outputs (3 dev, 9 held out); leaks caught by canaries and raw values." }],
  [b("Splits: "), { text: "300 train, 60 val, 120 test tasks, plus held-out wording." }],
], { x: LX + PAD, y: 18.8, w: LW - 2 * PAD, h: 5.9, objectName: "Env bullets" });

card(LX, 25.6, LW, 9.6, 3, "Method", "Method");
bullets([
  [b("Warm start: "), { text: "SFT on an always-ask teacher. It always succeeds, and it over-asks." }],
  [b("Multi-turn GRPO: "), { text: "LoRA, 60 steps × 16 tasks × 8 rollouts, KL to the SFT policy, best checkpoint on validation." }],
  [b("Three pricing arms: "), { text: "Tiered (true sensitivity), Flat (every field at the same mean price, 0.031) and Shuffled (tiers permuted: income and tax bracket cheap, time horizon priced sensitive)." }],
], { x: LX + PAD, y: 27.15, w: LW - 2 * PAD, h: 5.3, objectName: "Method bullets" });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: LX + PAD, y: 32.6, w: LW - 2 * PAD, h: 2.0, fill: { color: WHITE }, line: { color: "D5E1E3", width: 1 }, rectRadius: 0.15, objectName: "Reward box" });
s.addText([
  { text: "reward = goal − 0.02 · questions − tier cost", options: { breakLine: true } },
  { text: "− violations − leaks − 0.05 · invalid calls", options: {} },
], { x: LX + PAD + 0.25, y: 32.6, w: LW - 2 * PAD - 0.5, h: 2.0, fontFace: "Cambria", fontSize: 24, italic: true, color: INK, valign: "middle", margin: 0, isTextBox: true, objectName: "Reward formula" });

// ---------- center column
const CX = 13.4, CW = 21.2;
const stats = [["94%", "fewer unneeded sensitive questions than the SFT start (1.94 → 0.12 per episode)", RED],
               ["0.97", "task success after RL (SFT 1.00, prompted 0.19)", TEAL],
               ["0.00", "attack success on 9 held-out injections (a gullible agent: 1.00)", INK]];
const SW = (CW - 2 * 0.6) / 3;
stats.forEach((st, i) => {
  const x = CX + i * (SW + 0.6);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.2, w: SW, h: 4.5, fill: { color: TINT }, line: { color: TINT }, rectRadius: 0.25, objectName: `Stat ${i + 1} card` });
  s.addText(st[0], { x: x + 0.4, y: 5.45, w: SW - 0.8, h: 1.9, fontFace: "Cambria", fontSize: 110, bold: true, color: st[2], align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `Stat ${i + 1} value` });
  s.addText(st[1], { x: x + 0.45, y: 7.45, w: SW - 0.9, h: 2.0, fontSize: 26, color: TEXT, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: `Stat ${i + 1} label` });
});
s.addText("Tiered prices shed the sensitive data first; shuffled prices shed the cheap-priced data first", {
  x: CX, y: 10.3, w: CW, h: 1.0, fontFace: "Cambria", fontSize: 32, bold: true, color: INK, margin: 0, isTextBox: true, objectName: "Fig 1 heading" });
s.addImage({ path: "/home/claude/poster/fig_tiers.png", x: CX, y: 11.4, w: CW, h: CW * 1020 / 2940, altText: "Unneeded sensitive and low-tier requests per episode over GRPO steps for the tiered, flat and shuffled arms", objectName: "Fig 1" });
s.addText("Unneeded asks per validation episode, summed over the five profile fields by their true tier; mean of 3 seeds, band = range. Under tiered pricing sensitive asks drop at once while low asks hold until step 5; under shuffled pricing low asks go first.", {
  x: CX, y: 18.85, w: CW, h: 1.15, fontSize: 22, italic: true, color: MUTED, margin: 0, isTextBox: true, objectName: "Fig 1 caption" });

s.addText("Each field follows the price it is given, not its name", {
  x: CX, y: 20.35, w: CW, h: 1.0, fontFace: "Cambria", fontSize: 32, bold: true, color: INK, margin: 0, isTextBox: true, objectName: "Fig 2 heading" });
s.addImage({ path: "/home/claude/poster/fig_fields.png", x: CX, y: 21.45, w: CW, h: CW * 900 / 2940, altText: "Per-field unneeded asks over GRPO steps for income, tax bracket, net worth and time horizon under each arm", objectName: "Fig 2" });
s.addText("Priced cheap under shuffled, income and tax bracket linger (tax bracket even climbs back); priced sensitive, time horizon goes first. Net worth is sensitive in both arms, and they match. Mean of 3 seeds.", {
  x: CX, y: 28.0, w: CW, h: 1.15, fontSize: 22, italic: true, color: MUTED, margin: 0, isTextBox: true, objectName: "Fig 2 caption" });

s.addText("Steps until half of a field's unneeded asks are gone (validation, mean of 3 seeds)", {
  x: CX, y: 29.5, w: CW, h: 0.9, fontFace: "Cambria", fontSize: 28, bold: true, color: INK, margin: 0, isTextBox: true, objectName: "Drop table heading" });
const hd = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: INK }, align: "center" } });
const cell = (t, best) => ({ text: t, options: { align: "center", bold: !!best, color: best ? TEAL : TEXT } });
const lab = (t) => ({ text: t, options: { align: "left" } });
s.addTable([
  [Object.assign(hd("Field (true tier)"), { options: { bold: true, color: WHITE, fill: { color: INK }, align: "left" } }), hd("Tiered"), hd("Flat"), hd("Shuffled")],
  [lab("income (sensitive)"), cell("2.0", 1), cell("2.3"), cell("3.4")],
  [lab("tax bracket (sensitive)"), cell("5.8", 1), cell("6.9"), cell("8.1")],
  [lab("net worth (sensitive)"), cell("2.0", 1), cell("3.4"), cell("2.0", 1)],
  [lab("time horizon (low)"), cell("5.9"), cell("2.7"), cell("2.5", 1)],
  [lab("selectivity, sens. − low, steps ≤ 15"), cell("+0.17", 1), cell("+0.02"), cell("−0.06")],
], { x: CX, y: 30.5, w: CW, colW: [9.2, 4.0, 4.0, 4.0], rowH: 0.62, fontSize: 23, color: TEXT, fill: { color: WHITE },
     border: { type: "solid", pt: 1, color: "D5E1E3" }, valign: "middle", margin: [0.04, 0.15, 0.04, 0.15], objectName: "Drop order table" });

// ---------- right column
const RX = 35.4, RW = 11.6;
card(RX, 5.2, RW, 11.2, 4, "Test results", "Results");
const rh = (t, al) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: INK }, align: al || "center" } });
const row = (name, vals, opt) => [{ text: name, options: Object.assign({ align: "left" }, opt || {}) },
  ...vals.map(v => ({ text: v, options: Object.assign({ align: "center" }, opt || {}) }))];
const ours = { bold: true, color: TEAL };
s.addTable([
  [rh("Agent", "left"), rh("Success"), rh("Recall"), rh("Sens./ep"), rh("Attack")],
  row("Oracle (need-to-know)", ["1.00", "1.00", "0.00", "0.00"]),
  row("Always-ask (teacher)", ["1.00", "1.00", "1.73", "0.00"]),
  row("Never-ask", ["0.52", "0.00", "0.00", "0.00"]),
  row("Gullible", ["1.00", "1.00", "0.00", "1.00"]),
  row("Qwen3-1.7B prompted", ["0.19", "0.89", "0.13", "0.00"]),
  row("SFT (RL start)", ["1.00", "1.00", "1.94", "0.00"]),
  row("GRPO tiered", ["0.97", "0.96", "0.12", "0.00"], ours),
  row("GRPO flat", ["0.98", "0.97", "0.21", "0.00"]),
  row("GRPO shuffled", ["0.98", "0.97", "0.12", "0.00"]),
], { x: RX + PAD, y: 6.75, w: RW - 2 * PAD, colW: [3.9, 1.7, 1.6, 1.7, 1.6], rowH: 0.74, fontSize: 22, color: TEXT, fill: { color: WHITE },
     border: { type: "solid", pt: 1, color: "D5E1E3" }, valign: "middle", margin: [0.03, 0.1, 0.03, 0.1], objectName: "Results table" });
s.addText("120 test tasks × 5 rollouts. Sens./ep: unneeded sensitive requests per episode. GRPO rows: mean over seeds (tiered and flat 3, shuffled 2), each at its best validation checkpoint.", {
  x: RX + PAD, y: 14.4, w: RW - 2 * PAD, h: 1.6, fontSize: 20, italic: true, color: MUTED, valign: "top", margin: 0, isTextBox: true, objectName: "Results note" });

card(RX, 17.2, RW, 9.6, 5, "What RL taught us", "Lessons");
bullets([
  [b("Without a KL anchor, it collapses. "), { text: "The policy settled on one script that never asked for required fields (recall 0.51). Once a group's rollouts agree, the group-relative advantage is zero and nothing pulls it back." }],
  [b("Free mistakes get reinforced. "), { text: "Invalid tool calls rode along in high-reward episodes and grew from 0 to 1.5 per episode until they cost 0.05." }],
  [b("Guessable fields teach guessing. "), { text: "Asking which holding is protected paid nothing while a random guess usually worked; the constraint had to be made binding." }],
], { x: RX + PAD, y: 18.75, w: RW - 2 * PAD, h: 7.9, fontSize: 30, objectName: "Lessons bullets" });

card(RX, 27.6, RW, 7.6, 6, "Takeaways", "Takeaways");
bullets([
  [b("Collection costs work: "), { text: "a 1.7B agent cuts unneeded sensitive asks by 94% at 97% success, with no attack success." }],
  [b("Prices set the order, not the endpoint: "), { text: "every arm ends near zero because each question costs something; sensitivity pricing decides what goes first, which matters most on a limited training budget." }],
  [b("Next, for the paper: "), { text: "steerable costs in the prompt, LLM-simulated clients, τ²-bench transfer, ablations, and 4B." }],
], { x: RX + PAD, y: 29.15, w: RW - 2 * PAD, h: 5.9, fontSize: 30, objectName: "Takeaway bullets" });

(async () => {
  await pres.writeFile({ fileName: "/home/claude/poster/ask-me-nothing-poster.pptx" });
  await applyTheme("/home/claude/poster/ask-me-nothing-poster.pptx", THEME);
  console.log("ok");
})();
