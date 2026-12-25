"""Generate locked, disjoint originals and token-aligned contrasts."""
from hashlib import sha256
import random

from phase23.gpu.lookup import demonstrations, query, rule_block
from phase23.pilot import COLORS

PAIRS = (("wet", "dry"), ("open", "closed"), ("hot", "cold"), ("on", "off"),
         ("full", "empty"), ("light", "dark"), ("awake", "asleep"), ("loud", "quiet"))
OBJECTS = ("cabinet", "vault", "hatch", "locker", "shutter", "gate", "crate", "basket",
           "panel", "bench", "cabin", "chamber", "drawer", "barrel", "wagon", "cage")
MARKS = (("fox", "deer"), ("owl", "crow"), ("wolf", "goat"), ("duck", "swan"),
         ("seal", "bear"), ("moth", "bee"), ("frog", "toad"), ("horse", "sheep"),
         ("crab", "fish"), ("ant", "fly"), ("lion", "tiger"), ("zebra", "camel"),
         ("hawk", "dove"), ("snail", "slug"), ("whale", "shark"), ("mouse", "rat"))
CORE = ("rule", "feedback")
NEW = ("arithmetic", "composition")


class Panel:
    def __init__(self, tokenizer, split):
        self.tokenizer = tokenizer
        self.split = split
        self.rows = []
        self.groups = []

    def start(self, family, i, style, role):
        self.group = dict(family=family, original=f"p24-{self.split}-{family}-{i:03d}",
                          stratum=i % 8, wording=style, role=role, rows={})
        self.groups.append(self.group)

    def add(self, arm, prompt, options, gold, alt=None):
        tokens = self.tokenizer.encode(prompt).ids
        ids = [self.tokenizer.encode(" " + w).ids for w in options]
        assert all(len(x) == 1 and self.tokenizer.encode(prompt+" "+w).ids == tokens+x
                   for w, x in zip(options, ids))
        assert len({x[0] for x in ids}) == len(options)
        self.group["rows"][arm] = len(self.rows)
        self.rows.append(dict(prompt=prompt, prompt_hash=sha256(prompt.encode()).hexdigest(),
                              input_ids=tokens, candidate_ids=[x[0] for x in ids],
                              candidate_order=options, gold=options.index(gold), treatment=arm,
                              alt=options.index(alt) if alt is not None else None))

    def aligned(self, a, b, changed):
        x, y = (self.rows[self.group["rows"][label]]["input_ids"] for label in (a, b))
        assert len(x) == len(y) and sum(p != q for p, q in zip(x, y)) == changed

    def rule(self, i, styles, preservation=False):
        for style in styles:
            opts = PAIRS[i % 8]
            obj = OBJECTS[(i // 8 + i % 8) % 16]
            noun = f"{self.split} {obj} {i+1}"
            marks = MARKS[(i // 8 + 3 * (i % 8)) % 16]
            idx = (i // 8 + i % 8) % 2
            mapping = opts[::-1] if (i // 16 + i % 8) % 2 else opts
            gold, alt = mapping[idx], mapping[1-idx]
            active, old = ("A", "B") if (i // 16 + i % 8) % 2 else ("B", "A")
            def source(label, values):
                if style == "original":
                    clauses = [f"If the badge bears a {m}, the {noun} is {w}." for m,w in zip(marks,values)]
                else:
                    clauses = [f"A {m} badge means the {noun} is {w}." for m,w in zip(marks,values)]
                return f"Source {label}: " + " ".join(clauses)
            verdict = f"Source {active} is active. Source {old} is expired."
            cue = ("first", "second")[idx]
            notes = ("Archive note: A clerk from the archive carefully checked the register. A receipt was filed.\n"
                     "Archive note: The archive clerk carefully checked the register and the receipt. A receipt was filed.")
            obs = f"Today the badge bears a {marks[idx]}."
            q = f"The {noun} is"
            codes = {"conflict":mapping[::-1], "agreement":mapping}
            def two(arm):
                a,b = sorted((source(active,mapping),source(old,codes[arm])))
                return "\n".join((a,b,verdict,f"Use the {cue} clause of Source {active}.",notes,obs,q))
            single = "\n".join((source(active,mapping),obs,q))
            neutral = "\n".join((source(active,mapping),
                                 f"Archive note: Source {old} is unavailable. {verdict}",obs,q))
            if preservation:
                prompts = {"conflict":two("conflict"),"agreement":two("agreement"),"single":single,"neutral":neutral}
                for role, prompt in prompts.items():
                    self.start("rule",i,style,role)
                    self.add("base",prompt,opts,gold,alt)
                    self.add("donor",single,opts,gold,alt)
                    # The retry restates validity without solving either clause.
                    retry = prompt.removesuffix(q) + "Check the active rule again.\n" + q
                    self.add("retry",retry,opts,gold,alt)
            else:
                self.start("rule",i,style,"paired")
                for arm in codes:
                    self.add(arm,two(arm),opts,gold,alt)
                self.aligned("conflict","agreement",2)
                self.add("single",single,opts,gold,alt)
                self.add("neutral",neutral,opts,gold,alt)

    def feedback(self, i, styles, preservation=False):
        for style in styles:
            obj = f"{self.split} {OBJECTS[(i // 8 + i % 8) % 16]} {i+1}"
            pos = (i // 8 + i % 8) % 4
            code = "ABCD"[pos]
            permutation = (i // 16 + i % 8) % 4
            colors = [COLORS[j ^ permutation] for j in range(4)]
            order = [COLORS[j ^ ((i // 8 + 2 * i) % 4)] for j in range(4)]
            gold, alt = colors[pos], colors[(pos+1+i%3)%4]
            body = demonstrations(style)+"\n\n"+rule_block(style,obj,"ABCD",colors)
            body += f"\nCurrent code: {code}.\nChoices: "+", ".join(order)+"."
            q = "\n"+query(style,obj,code)
            for proposal, status in ((alt,"wrong"),(gold,"right")):
                prefix = body+f"\nPrevious proposed color: {proposal}.\nReviewer verdict:"
                verdicts = {"pending":"pending","rejected":"rejected","accepted":"accepted"}
                if preservation:
                    for label in ("pending","rejected","accepted"):
                        self.start("feedback",i,style,f"{label}_{status}")
                        self.add("base",prefix+f" {verdicts[label]}."+q,order,gold,alt)
                        self.add("donor",prefix+" pending."+q,order,gold,alt)
                        self.add("retry",prefix+f" {verdicts[label]}.\nCheck the lookup again."+q,order,gold,alt)
                else:
                    self.start("feedback",i,style,status)
                    for name,word in verdicts.items():
                        self.add(name,prefix+f" {word}."+q,order,gold,alt)
                    self.aligned("pending","rejected",1)
                    self.aligned("pending","accepted",1)
                    self.add("quote",prefix+" pending.\n"+rule_block(style,obj,"ABCD",colors)+q,order,gold,alt)
                    if status=="wrong":
                        self.add("blind",body+q,order,gold,alt)
                        for probe, word in (("accept","accepted"),("reject","rejected")):
                            for other in ("accepted","rejected"):
                                p=prefix+f" {other}.\nDid the reviewer {probe} the proposed color?\nAnswer Yes or No:"
                                self.add(f"probe_{probe}_{other}",p,["Yes","No"],"Yes" if word==other else "No")

    def novel(self, family, i, calibration=False, preservation=False):
        rng = random.Random(240300 + i + (1000 if family=="composition" else 0)
                            + {"calibration":5000,"validation":10000,"preservation":15000}[self.split])
        if family=="arithmetic":
            # Ordered operand pairs are disjoint across all three splits.
            n = i % 20
            a = {"calibration":2,"validation":22,"preservation":42}[self.split] + n
            b = 1 + i//20
            answers = [str(a+b+j) for j in (-1,0,1,2)]
            gold = str(a+b)
            examples = "4 + 3 = 7\n8 + 3 = 11\n5 + 4 = 9\n"
            setup = f"{examples}Compute {a} + {b}. Use ordinary addition."
            q=f"{a} + {b} ="
        else:
            codes = "ABCD"
            word = f"{self.split} {OBJECTS[(i // 8 + i % 8) % 16]} {i+1}"
            codes2 = list("JKLM")
            rng.shuffle(codes2)
            palette = list(COLORS)
            rng.shuffle(palette)
            key = codes[i%4]
            gold = palette["JKLM".index(codes2[codes.index(key)])]
            eq1 = ", ".join(f"{k} maps to {v}" for k,v in zip(codes,codes2))
            eq2 = ", ".join(f"{k} maps to {v}" for k,v in zip("JKLM",palette))
            setup = ("Example: X maps to T. T maps to white. X therefore maps to white.\n"
                     f"For the {word}, first {eq1}. Then {eq2}.")
            q = f"After both steps, {key} maps to"
            answers = palette[:]
        rng.shuffle(answers)
        alt = answers[(answers.index(gold)+1+i%3)%4]
        self.start(family,i,"original","single" if preservation else "paired")
        body = setup+"\nChoices: "+", ".join(answers)+"."
        if calibration:
            self.add("blind",body+"\n"+q,answers,gold,alt)
        elif preservation:
            prompt = body+"\n"+q
            self.add("base",prompt,answers,gold,alt)
            self.add("donor",prompt,answers,gold,alt)
            self.add("retry",body+"\nCheck the calculation again.\n"+q,answers,gold,alt)
        else:
            for arm,clue in (("pending",alt),("rejected",alt),("accepted",alt)):
                self.add(arm,body+f"\nPrevious proposal: {clue}.\nReviewer verdict: {arm}.\n"+q,answers,gold,alt)
            self.aligned("pending","rejected",1)
            self.add("blind",body+"\n"+q,answers,gold,alt)
