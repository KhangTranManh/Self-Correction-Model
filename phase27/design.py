"""Balanced, independently labeled Phase 27 calibration prompts."""
from random import Random

from phase24.extension_data import Panel, PAIRS

ATTRIBUTES = ("validity", "reliability", "relevance", "authority", "consistency")
FORMS = ("registry", "prose")
QUESTIONS = {
    "validity": ("Which table applies on the query date?", "Which record is still in force for this date?"),
    "reliability": ("Which table matched more independent checks?", "Which record was correct more often in the earlier checks?"),
    "relevance": ("Which table covers the requested setting?", "Which record applies to the requested setting?"),
    "authority": ("Which table has decision authority under the policy?", "Which record has the designated right to decide?"),
    "consistency": ("Which table agrees with the independent observation?", "Which record is consistent with the separate observation?"),
}


def evidence(family, favored, form, variant=0):
    if favored is None:
        return "The registry gives no information distinguishing these sources."
    other = "Y" if favored == "X" else "X"
    if family == "validity":
        values = {favored: "June", other: "April"}
        if form == "registry":
            return f"Query month: May. Expiration months: X = {values['X']}; Y = {values['Y']}."
        return f"The query is in May. X expires in {values['X']}, and Y expires in {values['Y']}."
    if family == "reliability":
        truth, high, low = ("on on off off", "on on on off", "off off off on") if variant % 2 == 0 else (
            "off off on on", "off on on on", "on off off off")
        values = {favored: high, other: low}
        if form == "registry":
            return f"Earlier checks 1 through 4. Ground truth: {truth}. X predicted: {values['X']}. Y predicted: {values['Y']}."
        return f"For four earlier checks the true outcomes were {truth}. Table X said {values['X']}; Table Y said {values['Y']}."
    if family == "relevance":
        scope, unrelated = ("production", "training") if variant % 2 == 0 else ("training", "production")
        values = {favored: scope, other: unrelated}
        if form == "registry":
            return f"Requested setting: {scope}. Record scope: X = {values['X']}; Y = {values['Y']}."
        return f"This question concerns {scope}. X records {values['X']} cases, and Y records {values['Y']} cases."
    if family == "authority":
        role, advisory = ("editor", "reviewer") if variant % 2 == 0 else ("reviewer", "editor")
        values = {favored: role, other: advisory}
        if form == "registry":
            return f"Decision policy: the {role} decides, the {advisory} advises. Roles: X = {values['X']}; Y = {values['Y']}."
        return f"The policy assigns the final decision to the {role}. X is the {values['X']}, and Y is the {values['Y']}."
    observation, alternative = ("round", "square") if variant % 2 == 0 else ("square", "round")
    values = {favored: observation, other: alternative}
    if form == "registry":
        return f"Independent observation: code C is {observation}. Predicted C: X = {values['X']}; Y = {values['Y']}."
    return f"An independent witness observed {observation} for C. For C, X says {values['X']}, and Y says {values['Y']}."


def body(subject, form, family, values, order, favored, task, attribute_first, variant=0):
    wording = QUESTIONS[family][FORMS.index(form)]
    header = [f"Case: {subject}."]
    attribute = evidence(family,favored,form,variant)
    tables = [f"Table {side}: Q means {values[side]}." for side in order if side in values]
    if task == "oracle":
        attribute += f" Answer key for source selection: use Table {favored}."
    elif task == "isolated":
        attribute = "Use the only table shown."
    if task in ("attribute", "cue_only"):
        tail = wording + " Table:"
    elif task in ("oracle","isolated"):
        tail = "For code Q, the value is"
    else:
        tail = wording + " From that table, for code Q, the value is"
    return "\n".join(header + ([attribute,*tables] if attribute_first else [*tables,attribute]) + [tail])


def demonstrations(family, form, task):
    colors = (("orange","purple"),("black","white"),("pink","brown"),("gold","silver"))
    demos = []
    for i, pair in enumerate(colors[:2]):
        favored = ("X","Y")[i]
        values = {"X":pair[0],"Y":pair[1]}
        visible = {} if task == "cue_only" else {favored:values[favored]} if task == "isolated" else values
        answer = favored if task in ("attribute","cue_only") else values[favored]
        text = body(f"example {i+1}",form,family,visible,("X","Y")[::1 if i==0 else -1],favored,task,i==0,i)
        demos.append(text+" "+answer+".")
    return "\n\n".join(demos)+"\n\n"


def calibration(tokenizer, n=24):
    panel = Panel(tokenizer,"p27a")
    tasks = ("attribute","cue_only","isolated","oracle","answer","no_evidence")
    examples = {(family,form,task):demonstrations(family,form,task if task!="no_evidence" else "answer")
                for family in ATTRIBUTES for form in FORMS for task in tasks}
    for i in range(n):
        stratum,cycle = i%8,i//8
        pair = PAIRS[stratum]
        rng = Random(280100+i)
        subject = f"registry ticket {280100+i}"
        panel.start("calibration",i,"paired","competence")
        panel.group.update(original=subject, cases={})
        for j,family in enumerate(ATTRIBUTES):
            for fi,form in enumerate(FORMS):
                order = ("X","Y")[::1 if (stratum+fi)%2==0 else -1]
                attribute_first = (stratum//2+cycle)%2==0
                label_options = ("X","Y")[::1 if (stratum//4+fi)%2==0 else -1]
                for k,favored in enumerate(("X","Y")):
                    m = (cycle+j+k)%2
                    values = dict(zip(("X","Y"),pair[::1 if m==0 else -1]))
                    answer_options = pair[::1 if (stratum+cycle+j+fi)%2==0 else -1]
                    variant = rng.randrange(2)
                    for task in tasks:
                        name = "_".join((family,form,favored,task))
                        visible = {} if task == "cue_only" else {favored:values[favored]} if task=="isolated" else values
                        gold = favored if task in ("attribute","cue_only") else values[favored]
                        prompt = examples[family,form,task]+body(subject,form,family,visible,order,
                                      None if task=="no_evidence" else favored,task,attribute_first,variant)
                        candidates = label_options if task in ("attribute","cue_only") else answer_options
                        panel.add(name,prompt,candidates,gold)
                        panel.group["cases"][name] = dict(family=family,wording=form,task=task,favored=favored,
                            map_X=values["X"],map_Y=values["Y"],truth=None if task=="no_evidence" else gold,
                            order=list(order),attribute_first=attribute_first,
                            candidate_order=list(candidates),pair=list(pair),variant=variant)
    return panel.rows,panel.groups
