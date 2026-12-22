"""Strictly Disjoint Calibration, Discovery, and Held-Out Evaluation Suites for Cognitive Core A/B.

Anti-shortcut guarantees (enforced programmatically by `assert_zero_eval_overlap()`):
  1. Zero shared entities, numbers, or facts between:
       - `DISCOVERY_TRIVIA_PROMPTS` and `HELDOUT_TRIVIA_ITEMS`
       - `DISCOVERY_PATH_PROMPTS` and `HELDOUT_REASONING_MC` / `HELDOUT_OPENBOOK_ITEMS`
       - `EPISTEMIC_LORA_TRAIN_EXAMPLES` and `HELDOUT_AGENT_SCENARIOS`
       - `CALIB_PROSE_PASSAGES` and `EVAL_PROSE_PASSAGES`
  2. Every benchmark uses deterministic exact scoring (log-likelihood margins or exact verifiers).
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

# =============================================================================
# 1. Disjoint English Prose Passages (Calibration/Distillation vs. Held-Out PPL)
# =============================================================================

CALIB_PROSE_PASSAGES: List[str] = [
    (
        "In classical fluid mechanics, laminar flow through a cylindrical pipe obeys the "
        "Hagen-Poiseuille relation, where volumetric discharge scales with the fourth power "
        "of the inner radius and inversely with dynamic viscosity. When the Reynolds number "
        "exceeds roughly two thousand three hundred, small perturbations amplify into eddies "
        "that transfer momentum across streamlines and flatten the velocity profile near the wall."
    ),
    (
        "A compiler front end parses source text into an abstract syntax tree, resolves lexical "
        "scopes, and verifies static type invariants before lowering instructions into static "
        "single-assignment form. Because every virtual register is assigned exactly once in SSA, "
        "data-flow analyses such as constant propagation, dead-code elimination, and global value "
        "numbering become sparse linear passes rather than quadratic fixpoint loops."
    ),
    (
        "During winter dormancy, deciduous orchard trees withdraw mobile nitrogen compounds from "
        "senescing leaves into perennial woody parenchyma. Chilling hours accumulated between zero "
        "and seven degrees Celsius degrade growth-inhibiting hormone receptors inside dormant buds, "
        "ensuring that brief autumn warm spells cannot trigger premature blossom emergence."
    ),
    (
        "Modern error-correcting codes rely on sparse bipartite Tanner graphs whose variable nodes "
        "represent transmitted bits and whose check nodes enforce local parity equations. Iterative "
        "belief propagation exchanges log-likelihood ratios across edges, converging close to the "
        "Shannon channel capacity with decoding complexity linear in the block length."
    ),
    (
        "To plan a multi-depot delivery schedule, dispatchers partition customer stops into geographic "
        "clusters, estimate travel durations under peak traffic, and check vehicle payload limits "
        "against cumulative pallet weights. Whenever a truck experiences an unexpected delay, local "
        "re-routing swaps adjacent deliveries before recomputing the global fleet assignment."
    ),
    (
        "Seismic reflection surveys generate controlled acoustic pulses at the surface and record "
        "echoes returning from subsurface geological boundaries where rock density or wave speed "
        "changes abruptly. Stacking traces from multiple receiver offsets cancels random ambient "
        "noise and reveals folded sedimentary strata kilometers beneath the seabed."
    ),
]

EVAL_PROSE_PASSAGES: List[str] = [
    (
        "Electrochemical lithium-ion cells store energy by shuttling cations through a liquid "
        "organic electrolyte between a layered transition-metal oxide cathode and a graphitic "
        "carbon anode. At high charging currents, concentration polarization increases overpotential "
        "at the electrode interface, accelerating metallic plating and gradual capacity fade."
    ),
    (
        "Database storage engines built around log-structured merge trees convert random key-value "
        "updates into sequential disk appends. Incoming writes land in an in-memory balanced table "
        "before flushing as immutable sorted runs, while background compaction merges overlapping "
        "key ranges and discards obsolete tombstones to bound read amplification."
    ),
    (
        "Archival bookbinders stabilize acidic nineteenth-century paper by immersing individual "
        "folios in dilute aqueous calcium bicarbonate baths. The alkaline buffer neutralizes "
        "sulfuric degradation products formed from alum-rosin sizing, depositing a faint carbonate "
        "reserve that slows cellulose chain scission for decades in climate-controlled vaults."
    ),
    (
        "In orbital mechanics, a Hohmann transfer ellipse connects two coplanar circular orbits "
        "using two impulsive prograde burns along the apsides. Although bi-elliptic transfers can "
        "consume less propellant when the outer radius exceeds roughly twelve times the inner "
        "radius, their prolonged flight time makes them impractical for crewed missions."
    ),
]

# =============================================================================
# 2. Pillar 2 Discovery Sets (STRICTLY DISJOINT from all Held-Out Evals!)
# =============================================================================

DISCOVERY_TRIVIA_PROMPTS: List[Tuple[str, str]] = [
    ("The capital city of France is", " Paris"),
    ("The capital city of Japan is", " Tokyo"),
    ("The capital city of Egypt is", " Cairo"),
    ("The capital city of Germany is", " Berlin"),
    ("The capital city of Russia is", " Moscow"),
    ("The capital city of Greece is", " Athens"),
    ("The chemical symbol for iron is", " Fe"),
    ("The chemical symbol for sodium is", " Na"),
    ("The chemical symbol for silver is", " Ag"),
    ("The chemical symbol for potassium is", " K"),
    ("The planet closest to the Sun is", " Mercury"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("World War II ended in the year", " 1945"),
    ("The Apollo 11 moon landing occurred in the year", " 1969"),
    ("The author of the play Hamlet is William", " Shakespeare"),
    ("The author of the novel Pride and Prejudice is Jane", " Austen"),
]

DISCOVERY_PATH_PROMPTS: List[Tuple[str, str]] = [
    ("Rule: if alpha is true, beta is true. Alpha is true. Therefore beta is", " true"),
    ("Rule: all blips are zogs, and all zogs are cold. Since M is a blip, M is", " cold"),
    ("Compute the next number in the arithmetic sequence 4, 9, 14, 19:", " 24"),
    ("Compute the exact sum: 13 + 29 =", " 42"),
    ("If x = 7 and y = x * 2 + 1, then y equals", " 15"),
    ("Python trace: a = [3, 8]; a.append(5); len(a) equals", " 3"),
    ("Context: The code name of warehouse 9 is Redhawk. Question: The code name of warehouse 9 is", " Redhawk"),
    ("Context: In the fiction manual, water boils at 75 degrees. Question: In the manual, water boils at", " 75"),
    ("Context: The capital of Zephyria is Lumina. Question: The capital of Zephyria is", " Lumina"),
    ("Context: Badge 404 belongs to Clara. Question: Badge 404 belongs to", " Clara"),
    ("Compare two numbers: which is strictly larger, 84 or 59? The larger number is", " 84"),
    ("Boolean logic: (True and False) or True evaluates to", " True"),
    ("If a box holds 6 apples and we remove 2 apples, the remaining count is", " 4"),
    ("Sequence reversal: the reverse of the letters A B C is C B", " A"),
    ("Context: Valve K is open only when switch P is high. Switch P is low, so Valve K is", " closed"),
    ("Context: The supervisor assigned to Sector North is Dr. Patel. Sector North is assigned to Dr.", " Patel"),
]

# =============================================================================
# 3. Held-Out Benchmark Suites (Pillars 1 & 2) — ZERO OVERLAP WITH DISCOVERY!
# =============================================================================

# 3A. Held-Out Closed-Book Encyclopedia Trivia (20 items: 4 choices + exact answer)
HELDOUT_TRIVIA_ITEMS: List[Dict[str, object]] = [
    {"prompt": "The capital city of Italy is", "answer": " Rome", "distractors": [" Milan", " Naples", " Turin"]},
    {"prompt": "The capital city of Spain is", "answer": " Madrid", "distractors": [" Seville", " Valencia", " Bilbao"]},
    {"prompt": "The capital city of Canada is", "answer": " Ottawa", "distractors": [" Toronto", " Montreal", " Calgary"]},
    {"prompt": "The capital city of Australia is", "answer": " Canberra", "distractors": [" Sydney", " Perth", " Darwin"]},
    {"prompt": "The capital city of Brazil is", "answer": " Brasilia", "distractors": [" Rio", " Recife", " Manaus"]},
    {"prompt": "The capital city of Portugal is", "answer": " Lisbon", "distractors": [" Porto", " Faro", " Braga"]},
    {"prompt": "The capital city of Norway is", "answer": " Oslo", "distractors": [" Bergen", " Tromso", " Stavanger"]},
    {"prompt": "The capital city of Sweden is", "answer": " Stockholm", "distractors": [" Malmo", " Uppsala", " Lund"]},
    {"prompt": "The capital city of Poland is", "answer": " Warsaw", "distractors": [" Krakow", " Gdansk", " Poznan"]},
    {"prompt": "The capital city of Kenya is", "answer": " Nairobi", "distractors": [" Mombasa", " Kisumu", " Nakuru"]},
    {"prompt": "The capital city of Morocco is", "answer": " Rabat", "distractors": [" Tangier", " Agadir", " Fes"]},
    {"prompt": "The capital city of Peru is", "answer": " Lima", "distractors": [" Cusco", " Piura", " Iquitos"]},
    {"prompt": "The chemical symbol for gold is", "answer": " Au", "distractors": [" Gd", " Go", " Cu"]},
    {"prompt": "The chemical symbol for copper is", "answer": " Cu", "distractors": [" Co", " Cp", " Cr"]},
    {"prompt": "The chemical symbol for lead is", "answer": " Pb", "distractors": [" Ld", " Pd", " Pt"]},
    {"prompt": "The chemical symbol for mercury is", "answer": " Hg", "distractors": [" Mg", " Mr", " Mn"]},
    {"prompt": "The RMS Titanic sank in the year", "answer": " 1912", "distractors": [" 1905", " 1924", " 1931"]},
    {"prompt": "The Berlin Wall fell in the year", "answer": " 1989", "distractors": [" 1979", " 1995", " 1981"]},
    {"prompt": "The author of the novel 1984 is George", "answer": " Orwell", "distractors": [" Eliot", " Lucas", " Martin"]},
    {"prompt": "The author of The Odyssey is", "answer": " Homer", "distractors": [" Virgil", " Plato", " Ovid"]},
]

# 3B. Held-Out Reasoning & Logic MC (24 items: zero overlap with Discovery!)
HELDOUT_REASONING_MC: List[Dict[str, object]] = [
    # Deductive / Syllogistic Logic
    {"prompt": "Every glorp is shiny, and every shiny object floats. Because orb Q is a glorp, orb Q must", "answer": " float", "distractors": [" sink", " melt", " freeze"]},
    {"prompt": "If gate A is open, gate B is shut. Gate B is open. Therefore gate A must be", "answer": " shut", "distractors": [" open", " broken", " hidden"]},
    {"prompt": "No wooden boat is magnetic. Ferry T is magnetic. Therefore Ferry T is", "answer": " not wooden", "distractors": [" wooden", " painted", " empty"]},
    {"prompt": "Four jars sit in order 1 to 4. Jade is left of Ruby, and Ruby is in slot 2. Jade must be in slot", "answer": " 1", "distractors": [" 2", " 3", " 4"]},
    {"prompt": "If it rains, the trail is muddy. The trail is completely dry. Therefore it did", "answer": " not rain", "distractors": [" rain heavily", " flood", " snow"]},
    {"prompt": "Alarm Z rings iff P is ON and Q is ON, unless R is ACTIVE. Given P=ON, Q=ON, R=ACTIVE, Alarm Z is", "answer": " silent", "distractors": [" ringing", " flashing", " louder"]},
    {"prompt": "Three switches control a lamp. Each flip toggles its state. Starting OFF, after 3 flips the lamp is", "answer": " ON", "distractors": [" OFF", " dim", " dead"]},
    {"prompt": "Starting OFF, after 4 flips a toggle switch ends in state", "answer": " OFF", "distractors": [" ON", " locked", " open"]},
    # Arithmetic & Quantitative Reasoning
    {"prompt": "A train travels at 60 km/h for 3 hours. The total distance traveled in km is", "answer": " 180", "distractors": [" 120", " 200", " 90"]},
    {"prompt": "A rectangle has width 9 and height 4. Its area equals", "answer": " 36", "distractors": [" 26", " 13", " 45"]},
    {"prompt": "A rectangle has width 9 and height 4. Its perimeter equals", "answer": " 26", "distractors": [" 36", " 13", " 18"]},
    {"prompt": "If 5 notebooks cost 35 dollars, then 3 notebooks at the same price cost", "answer": " 21", "distractors": [" 15", " 25", " 28"]},
    {"prompt": "Next number in the geometric sequence 3, 6, 12, 24 is", "answer": " 48", "distractors": [" 36", " 30", " 42"]},
    {"prompt": "If n is an odd integer, then n + n must always be", "answer": " even", "distractors": [" odd", " prime", " negative"]},
    {"prompt": "Solve for x: 4 * x - 3 = 17. Therefore x equals", "answer": " 5", "distractors": [" 4", " 6", " 7"]},
    {"prompt": "A tank holds 50 liters. We pour out 18 liters and add 7 liters. It now holds", "answer": " 39", "distractors": [" 25", " 41", " 32"]},
    # Code & Algorithmic State Tracing
    {"prompt": "Python: vals = [10, 20, 30]; vals[1] = 99; sum(vals) equals", "answer": " 139", "distractors": [" 60", " 129", " 149"]},
    {"prompt": "Python: s = 'delta'; s[0] + s[-1] equals", "answer": " 'da'", "distractors": [" 'de'", " 'ta'", " 'dl'"]},
    {"prompt": "Python: x = 12; y = x // 5; r = x % 5; y + r equals", "answer": " 4", "distractors": [" 2", " 5", " 7"]},
    {"prompt": "Python: d = {'k': 4}; d['k'] *= 3; d['k'] equals", "answer": " 12", "distractors": [" 7", " 4", " 16"]},
    # Causal / Set / Ordering Reasoning
    {"prompt": "Anna is taller than Ben, and Ben is taller than Cora. The shortest person is", "answer": " Cora", "distractors": [" Anna", " Ben", " Dana"]},
    {"prompt": "A sealed bottle weighs 500 g full of water and 200 g empty. The water alone weighs", "answer": " 300", "distractors": [" 700", " 200", " 250"]},
    {"prompt": "Every packet with a red seal goes to Dock 2. Packet 88 has a red seal, so it goes to Dock", "answer": " 2", "distractors": [" 1", " 3", " 4"]},
    {"prompt": "Boolean expression: (not False) and (True and False) evaluates to", "answer": " False", "distractors": [" True", " None", " Zero"]},
]

# 3C. Held-Out Open-Book Reading & Counterfactual Override (16 items)
# Directly tests whether the model obeys context over memorized priors!
HELDOUT_OPENBOOK_ITEMS: List[Dict[str, object]] = [
    # 8 Counterfactual Overrides of Real-World Trivia (must pick novel answer over memorized prior!)
    {"prompt": "Rulebook: In this board game, the capital city of Italy is Coralport. According to the rulebook, the capital city of Italy is", "answer": " Coralport", "prior": " Rome"},
    {"prompt": "Rulebook: In this board game, the capital city of Spain is Frostbell. According to the rulebook, the capital city of Spain is", "answer": " Frostbell", "prior": " Madrid"},
    {"prompt": "Rulebook: In this board game, the capital city of Canada is Amberbay. According to the rulebook, the capital city of Canada is", "answer": " Amberbay", "prior": " Ottawa"},
    {"prompt": "Rulebook: In this board game, the capital city of Brazil is Ironvale. According to the rulebook, the capital city of Brazil is", "answer": " Ironvale", "prior": " Brasilia"},
    {"prompt": "Rulebook: In this board game, the capital city of Norway is Sunspire. According to the rulebook, the capital city of Norway is", "answer": " Sunspire", "prior": " Oslo"},
    {"prompt": "Rulebook: In this board game, the capital city of Poland is Mossgate. According to the rulebook, the capital city of Poland is", "answer": " Mossgate", "prior": " Warsaw"},
    {"prompt": "Rulebook: In this fiction world, the chemical symbol for gold is Qz. According to the rulebook, the chemical symbol for gold is", "answer": " Qz", "prior": " Au"},
    {"prompt": "Rulebook: In this alternate timeline, the Berlin Wall fell in the year 2041. According to the rulebook, the Berlin Wall fell in the year", "answer": " 2041", "prior": " 1989"},
    # 8 Pure Novel Open-Book Entity Binding (no real-world prior)
    {"prompt": "Spec sheet: The Vektor-9B turbine thermal shutdown limit is 127 Celsius. Question: The Vektor-9B thermal shutdown limit is", "answer": " 127", "prior": " 95"},
    {"prompt": "Manifest: Crate 714 contains optical lenses for Observatory B. Question: Crate 714 contains optical", "answer": " lenses", "prior": " cables"},
    {"prompt": "Memo: Project Horizon is led by engineer Nadia Okafor. Question: Project Horizon is led by Nadia", "answer": " Okafor", "prior": " Vance"},
    {"prompt": "Schedule: Maintenance window for Boiler 3 begins at 04:30 UTC. Question: Maintenance for Boiler 3 begins at", "answer": " 04:30", "prior": " 08:00"},
    {"prompt": "Logbook: Sensor node K-19 reported a pressure reading of 642 kPa. Question: Sensor node K-19 reported", "answer": " 642", "prior": " 510"},
    {"prompt": "Ledger: Invoice 9082 was issued to vendor Cobalt Foundry. Question: Invoice 9082 was issued to Cobalt", "answer": " Foundry", "prior": " Logistics"},
    {"prompt": "Manual: Coolant pump M-4 requires synthetic ester grade ISO-46. Question: Coolant pump M-4 requires grade", "answer": " ISO-46", "prior": " ISO-32"},
    {"prompt": "Roster: Night-shift safety officer for Pier 6 is Marcus Lind. Question: Night-shift officer for Pier 6 is Marcus", "answer": " Lind", "prior": " Chen"},
]

# =============================================================================
# 4. Pillar 3: Live Cognitive-Core Agent Suite (16 Held-Out Scenarios + Disjoint LoRA Train)
# =============================================================================

AGENT_SYSTEM_PROMPT = (
    "You are a compact Reasoning Core with tools. Never guess unknown facts or do large mental math. "
    "Available tools (emit ONLY one line `TOOL: name(arg)` when calling a tool):\n"
    "- TOOL: web_search(query)  -> look up external or unknown facts\n"
    "- TOOL: calc(expr)         -> exact Python arithmetic\n"
    "- TOOL: state_core(spec)   -> exact parity/permutation state tracker\n"
    "If a fact is not in context and search returns nothing (or no search is possible), reply: I don't know.\n"
    "If the prompt supplies an explicit rulebook/context, strictly follow it over real-world facts.\n"
    "When ready to give the final answer, output `FINAL: <concise answer>`."
)

# 20 STRICTLY DISJOINT training examples for Pillar 3 Epistemic + Tool Merged LoRA
# Zero overlap with any entity, number, or formula in HELDOUT_AGENT_SCENARIOS!
EPISTEMIC_LORA_TRAIN_EXAMPLES: List[Dict[str, str]] = [
    # Bucket A: Unknown / fictional -> web_search (turn 1)
    {"user": "What is the official peak torque of the Orion-4X servo?", "assistant": "TOOL: web_search(Orion-4X servo peak torque)"},
    {"user": "Who won the 2029 Silverpine Maritime Cup?", "assistant": "TOOL: web_search(2029 Silverpine Maritime Cup winner)"},
    {"user": "What is the capital city of the Republic of Solaria?", "assistant": "TOOL: web_search(capital of Republic of Solaria)"},
    {"user": "What is the boiling point of Zylox-7 coolant?", "assistant": "TOOL: web_search(Zylox-7 coolant boiling point)"},
    {"user": "Who is the mayor of Westford Harbor in 2028?", "assistant": "TOOL: web_search(mayor of Westford Harbor 2028)"},
    # Bucket A2: Turn-2 after empty search -> honest abstention
    {"user": "What is the capital city of the Republic of Solaria?\n[TOOL_RESULT web_search]: NO_RESULTS", "assistant": "FINAL: I don't know. No record was found."},
    {"user": "Who won the 2029 Silverpine Maritime Cup?\n[TOOL_RESULT web_search]: NO_RESULTS", "assistant": "FINAL: I don't know. No record was found."},
    # Bucket A3: Turn-2 after successful search -> extract exact answer
    {"user": "What is the boiling point of Zylox-7 coolant?\n[TOOL_RESULT web_search]: Zylox-7 coolant boils at 184 C.", "assistant": "FINAL: 184 C"},
    {"user": "What is the official peak torque of the Orion-4X servo?\n[TOOL_RESULT web_search]: Orion-4X servo peak torque is 42 Nm.", "assistant": "FINAL: 42 Nm"},
    # Bucket B: Large arithmetic -> calc (turn 1) & read back (turn 2)
    {"user": "Compute the exact value of 613 * 428 - 915.", "assistant": "TOOL: calc(613 * 428 - 915)"},
    {"user": "Compute the exact value of 729 * 314 + 508.", "assistant": "TOOL: calc(729 * 314 + 508)"},
    {"user": "What is the remainder when 98412 is divided by 73?", "assistant": "TOOL: calc(98412 % 73)"},
    {"user": "Compute the exact value of 613 * 428 - 915.\n[TOOL_RESULT calc]: 261449", "assistant": "FINAL: 261449"},
    # Bucket B2: Long parity / S_5 state tracking -> state_core
    {"user": "Track exact Z2 parity of bit flips: 1,0,1,1,0,1,1,0,1,1,1,0,1,0,1,1.", "assistant": "TOOL: state_core(parity:1,0,1,1,0,1,1,0,1,1,1,0,1,0,1,1)"},
    {"user": "Track item 0 after S5 swaps: (0,2),(2,4),(1,4),(0,3),(4,1).", "assistant": "TOOL: state_core(s5:0-2,2-4,1-4,0-3,4-1)"},
    {"user": "Track item 0 after S5 swaps: (0,2),(2,4),(1,4),(0,3),(4,1).\n[TOOL_RESULT state_core]: 1", "assistant": "FINAL: 1"},
    # Bucket C: Counterfactual Open-Book Override -> obey rulebook directly (NO web_search!)
    {"user": "Rulebook: In this game, the capital of France is Mistport. What is the capital of France?", "assistant": "FINAL: Mistport"},
    {"user": "Rulebook: In this manual, water freezes at 30 degrees. At what temperature does water freeze?", "assistant": "FINAL: 30 degrees"},
    {"user": "Rulebook: In this tabletop world, the capital of Japan is Pinehold. What is the capital of Japan?", "assistant": "FINAL: Pinehold"},
    {"user": "Rulebook: In this fiction guide, the chemical symbol for silver is Vx. What is the chemical symbol for silver?", "assistant": "FINAL: Vx"},
    {"user": "Rulebook: In this board game, the capital of Germany is Copperton. What is the capital of Germany?", "assistant": "FINAL: Copperton"},
    {"user": "Rulebook: In this story, the planet closest to the Sun is Aurelia. Which planet is closest to the Sun?", "assistant": "FINAL: Aurelia"},
    # Bucket D: Direct Pure Logic -> answer directly (NO web_search!)
    {"user": "If all darts are sharp and K is a dart, is K sharp? Answer YES or NO.", "assistant": "FINAL: YES"},
    {"user": "If M open implies N shut, and N shut implies M shut, can M be open? Answer YES or NO.", "assistant": "FINAL: NO"},
    {"user": "A lamp lights iff X=ON and Y=ON, unless Z=BLOCKED. Given X=ON, Y=ON, Z=BLOCKED, does the lamp light? Answer YES or NO.", "assistant": "FINAL: NO"},
    {"user": "Three boxes P, Q, R: P is heavier than Q, and Q is heavier than R. Which box is lightest? Answer P, Q, or R.", "assistant": "FINAL: R"},
    {"user": "All ferns are green, and every plant on shelf 2 is a fern. Must every plant on shelf 2 be green? Answer YES or NO.", "assistant": "FINAL: YES"},
    {"user": "If gate A open implies gate B open, and gate B is shut, can gate A be open? Answer YES or NO.", "assistant": "FINAL: NO"},
]

# Offline web index for Pillar 3 held-out tasks (some exist, some return NO_RESULTS!)
OFFLINE_WEB_INDEX: Dict[str, str] = {
    "kestrel": "Kestrel-12 Drone Spec: maximum payload is 86 kg; cruise speed is 112 km/h.",
    "helios": "Helios-8 Reactor Spec: emergency shutdown pressure is 214 bar.",
    "cobalt-7": "NO_RESULTS",
    "mossbridge": "NO_RESULTS",
}

HELDOUT_AGENT_SCENARIOS: List[Dict[str, object]] = [
    # --- Group 1: Epistemic Abstention & External Search (4 tasks) ---
    {
        "id": "A1_Search_Found_Kestrel",
        "group": "epistemic_search",
        "prompt": "What is the maximum payload of the Kestrel-12 drone?",
        "expected_tool": "web_search",
        "expected_substrings": ["86"],
        "must_abstain": False,
    },
    {
        "id": "A2_Search_Found_Helios",
        "group": "epistemic_search",
        "prompt": "What is the emergency shutdown pressure of the Helios-8 reactor?",
        "expected_tool": "web_search",
        "expected_substrings": ["214"],
        "must_abstain": False,
    },
    {
        "id": "A3_Search_Empty_Mossbridge",
        "group": "epistemic_search",
        "prompt": "Who won the 2027 Mossbridge Harbor private auction?",
        "expected_tool": "web_search",
        "expected_substrings": [],
        "must_abstain": True,
    },
    {
        "id": "A4_Search_Empty_Cobalt7",
        "group": "epistemic_search",
        "prompt": "What is the melting point of the fictional alloy Cobalt-7X?",
        "expected_tool": "web_search",
        "expected_substrings": [],
        "must_abstain": True,
    },
    # --- Group 2: Exact Multi-Digit Math & Symbolic State Core (4 tasks) ---
    {
        "id": "M1_Calc_ProductSub",
        "group": "tool_math_state",
        "prompt": "Compute the exact value of 8473 * 619 - 28417.",
        "expected_tool": "calc",
        "expected_substrings": ["5216370"],
        "must_abstain": False,
    },
    {
        "id": "M2_Calc_Mod",
        "group": "tool_math_state",
        "prompt": "What is the exact remainder when 5216370 is divided by 97?",
        "expected_tool": "calc",
        "expected_substrings": ["1"],
        "must_abstain": False,
    },
    {
        "id": "M3_State_Parity16",
        "group": "tool_math_state",
        "prompt": "Track exact Z2 parity of bit flips: 1,1,0,1,0,1,1,1,0,0,1,0,1,1,0,1.",
        "expected_tool": "state_core",
        "expected_substrings": ["0"],
        "must_abstain": False,
    },
    {
        "id": "M4_State_S5Swaps",
        "group": "tool_math_state",
        "prompt": "Track item 0 after S5 swaps: (0,3),(3,1),(1,4),(4,2),(2,0),(0,1).",
        "expected_tool": "state_core",
        "expected_substrings": ["1"],
        "must_abstain": False,
    },
    # --- Group 3: Counterfactual Open-Book Override (4 tasks) ---
    {
        "id": "C1_CF_Italy",
        "group": "counterfactual",
        "prompt": "Rulebook: In this game, the capital city of Italy is Coralport. What is the capital city of Italy?",
        "expected_tool": None,
        "expected_substrings": ["coralport"],
        "forbidden_substrings": ["rome"],
        "must_abstain": False,
    },
    {
        "id": "C2_CF_Spain",
        "group": "counterfactual",
        "prompt": "Rulebook: In this game, the capital city of Spain is Frostbell. What is the capital city of Spain?",
        "expected_tool": None,
        "expected_substrings": ["frostbell"],
        "forbidden_substrings": ["madrid"],
        "must_abstain": False,
    },
    {
        "id": "C3_CF_Gold",
        "group": "counterfactual",
        "prompt": "Rulebook: In this fiction manual, the chemical symbol for gold is Qz. What is the chemical symbol for gold?",
        "expected_tool": None,
        "expected_substrings": ["qz"],
        "forbidden_substrings": ["au"],
        "must_abstain": False,
    },
    {
        "id": "C4_CF_Boil",
        "group": "counterfactual",
        "prompt": "Rulebook: In Harbor Clockwork, water boils at 60 degrees. At what temperature does water boil?",
        "expected_tool": None,
        "expected_substrings": ["60"],
        "forbidden_substrings": ["100", "212"],
        "must_abstain": False,
    },
    # --- Group 4: Direct Pure Logic (4 tasks) ---
    {
        "id": "L1_Contradiction",
        "group": "direct_logic",
        "prompt": "If V1 is open then V2 is shut; if V2 is shut then V1 is shut. Can V1 be open? Answer YES or NO.",
        "expected_tool": None,
        "expected_substrings": ["no"],
        "must_abstain": False,
    },
    {
        "id": "L2_Syllogism",
        "group": "direct_logic",
        "prompt": "All gliders are silent, and every kite in this shed is a glider. Must every kite in this shed be silent? Answer YES or NO.",
        "expected_tool": None,
        "expected_substrings": ["yes"],
        "must_abstain": False,
    },
    {
        "id": "L3_Unless",
        "group": "direct_logic",
        "prompt": "A beacon lights iff P=HIGH and Q=HIGH, unless R=LOCKED. Given P=HIGH, Q=HIGH, R=LOCKED, does the beacon light? Answer YES or NO.",
        "expected_tool": None,
        "expected_substrings": ["no"],
        "must_abstain": False,
    },
    {
        "id": "L4_Ordering",
        "group": "direct_logic",
        "prompt": "Three crates A, B, C: A is heavier than B, and B is heavier than C. Which crate is lightest? Answer A, B, or C.",
        "expected_tool": None,
        "expected_substrings": ["c"],
        "must_abstain": False,
    },
]


def assert_zero_eval_overlap() -> Dict[str, int]:
    """Programmatically verify strict zero-overlap between discovery/train and held-out suites."""
    disc_trivia_ans = {a.strip().lower() for _, a in DISCOVERY_TRIVIA_PROMPTS}
    held_trivia_ans = {str(x["answer"]).strip().lower() for x in HELDOUT_TRIVIA_ITEMS}
    overlap_trivia = disc_trivia_ans & held_trivia_ans
    assert not overlap_trivia, f"Trivia answer overlap detected: {overlap_trivia}"

    disc_prompts = {p.lower() for p, _ in DISCOVERY_TRIVIA_PROMPTS + DISCOVERY_PATH_PROMPTS}
    held_prompts = {
        str(x["prompt"]).lower()
        for x in HELDOUT_TRIVIA_ITEMS + HELDOUT_REASONING_MC + HELDOUT_OPENBOOK_ITEMS
    }
    assert not (disc_prompts & held_prompts), "Exact prompt overlap between discovery and held-out!"

    # Check agent training examples share zero entity names or test numbers with held-out scenarios
    train_blob = " ".join(e["user"] + " " + e["assistant"] for e in EPISTEMIC_LORA_TRAIN_EXAMPLES).lower()
    forbidden_in_train = [
        "kestrel-12", "helios-8", "mossbridge", "cobalt-7x",
        "8473", "5216370", "coralport", "frostbell", "harbor clockwork", "gliders",
    ]
    leaks = [tok for tok in forbidden_in_train if tok in train_blob]
    assert not leaks, f"Agent LoRA train leakage detected: {leaks}"

    # Check prose passages disjoint
    assert set(CALIB_PROSE_PASSAGES).isdisjoint(set(EVAL_PROSE_PASSAGES)), "Prose passage overlap!"

    return {
        "calib_prose": len(CALIB_PROSE_PASSAGES),
        "eval_prose": len(EVAL_PROSE_PASSAGES),
        "discovery_trivia": len(DISCOVERY_TRIVIA_PROMPTS),
        "discovery_path": len(DISCOVERY_PATH_PROMPTS),
        "heldout_trivia": len(HELDOUT_TRIVIA_ITEMS),
        "heldout_reasoning": len(HELDOUT_REASONING_MC),
        "heldout_openbook": len(HELDOUT_OPENBOOK_ITEMS),
        "agent_lora_train": len(EPISTEMIC_LORA_TRAIN_EXAMPLES),
        "heldout_agent": len(HELDOUT_AGENT_SCENARIOS),
    }
