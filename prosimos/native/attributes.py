"""Compile attribute generators and data-dependent routing and priority rules."""

import cimba as cb

from .expressions import Compiler, Function, Op


def choice(c, options, probabilities):
    done = []
    remaining = sum(probabilities)
    for value, weight in zip(options[:-1], probabilities[:-1]):
        c.literal(0)
        c.literal(1)
        c.emit(Op.CALL, int(Function.UNIFORM) * 256 + 2)  # uniform(0, 1)
        c.literal(weight / remaining if remaining else 0)
        c.emit(Op.LT)
        skip = c.emit(Op.JUMP_FALSE)
        c.literal(value)
        done.append(c.emit(Op.JUMP))
        c.args[skip] = len(c.code)
        remaining -= weight
    c.literal(options[-1])
    for pos in done:
        c.args[pos] = len(c.code)


def generator(c, attr, distributions, convert):
    spec = attr.value
    if hasattr(spec, "generate_sample"):
        c.emit(Op.DRAW, len(distributions))
        distributions.append(convert(spec))
    elif isinstance(spec, dict) and "options" in spec:
        choice(c, spec["options"], spec["probabilities"])
    elif isinstance(spec, dict) and "transitions" in spec:
        done = []
        for state, weights in spec["transitions"].items():
            c.emit(Op.LOAD, c.names[attr.name])
            c.literal(state)
            c.emit(Op.EQ)
            if state == "" and None not in spec["transitions"]:
                # PIX emits the empty-string state for the first observed value.
                c.emit(Op.PRESENT, c.names[attr.name])
                c.emit(Op.NOT)
                c.emit(Op.OR)
            skip = c.emit(Op.JUMP_FALSE)
            choice(c, list(weights), list(weights.values()))
            done.append(c.emit(Op.JUMP))
            c.args[skip] = len(c.code)
        c.emit(Op.LOAD, c.names[attr.name])
        for pos in done:
            c.args[pos] = len(c.code)
    elif isinstance(spec, str):
        c.expression(spec)
    else:
        done = []
        for conditions, formula in spec:
            if conditions is True:
                c.literal(True)
            else:
                c.literal(True)
                for condition in conditions:
                    c.expression(condition)
                    c.emit(Op.AND)
            skip = c.emit(Op.JUMP_FALSE)
            c.expression(formula)
            done.append(c.emit(Op.JUMP))
            c.args[skip] = len(c.code)
        c.literal(0)
        for pos in done:
            c.args[pos] = len(c.code)
    program = c.finish()
    program.clamp = isinstance(spec, str)
    program.markov = isinstance(spec, dict) and "transitions" in spec
    return program


def condition(c, rule):
    comparisons = {"=": Op.EQ, "==": Op.EQ, "!=": Op.NE, "<": Op.LT, "<=": Op.LE, ">": Op.GT, ">=": Op.GE}
    c.literal(False)
    for conjunction in rule.or_rule.or_rules:
        c.literal(True)
        for atom in conjunction.and_rules:
            slot = c.names.get(atom.attribute, -1)
            c.emit(Op.PRESENT, slot)
            c.emit(Op.LOAD, slot)
            if atom.condition == "in":
                low, high = atom.value
                c.literal(low)
                c.emit(Op.GE)
                c.emit(Op.LOAD, slot)
                c.literal(high)
                c.emit(Op.LE)
                c.emit(Op.AND)
            else:
                value = atom.value
                if atom.condition in ("<", "<=", ">", ">=", "!="):
                    try:
                        value = float(value)
                        c.emit(Op.COERCE)
                    except (TypeError, ValueError):
                        pass
                c.literal(value)
                c.emit(comparisons.get(atom.condition, Op.EQ))
            c.emit(Op.AND)
            c.emit(Op.AND)
        c.emit(Op.OR)
    return c.finish()


def configure(model, setup, nodes, arcs, convert):
    attrs = setup.all_attributes
    columns = list(dict.fromkeys(attrs.get_all_columns_generated()))
    names = {v: i for i, v in enumerate(columns)}
    strings = {}
    programs, slots, draws = [], [], []
    new = lambda: Compiler(names, strings)

    def add(attr):
        slots.append(names[attr.name])
        programs.append(generator(new(), attr, draws, convert))
        return len(programs) - 1

    globals_ = attrs.global_definitions.attributes
    model.global_slots = cb.Array([name in globals_ for name in columns])
    model.globals_init = cb.Array([add(attr) for attr in globals_.values()])
    model.cases_init = cb.Array([add(attr) for attr in attrs.case_attributes.attributes])
    model.on_first = cb.Array([add(attr) for attr in attrs.global_case_attributes.attributes])
    for key, index in nodes.items():
        node = model.nodes[index]
        updates = []
        for collection in (attrs.global_event_attributes, attrs.event_attributes):
            updates.extend(add(attr) for attr in collection.attributes.get(key, {}).values())
        if updates:
            node.updates = cb.Array(updates)
        gateway = setup.gateway_conditions.get(key)
        if gateway is None:
            continue
        tests = []
        for flow in setup.bpmn_graph.element_info[key].outgoing_flows:
            test = -2
            if gateway.get_default_path() == flow:
                node.default_arc = arcs[flow]
            if flow in gateway.candidates_list:
                test = -1
                rule = gateway.rules_list[gateway.candidates_list.index(flow)]
                if rule:
                    test = len(programs)
                    programs.append(condition(new(), rule))
                    slots.append(-1)
            tests.append(test)
        if any(rule >= -1 for rule in tests):
            node.tests = cb.Array(tests)
    priorities, levels = [], []
    for rule in setup.prioritisation_rules.all_rules:
        priorities.append(len(programs))
        programs.append(condition(new(), rule))
        slots.append(-1)
        levels.append(rule.priority)
    model.priorities = cb.Array(priorities)
    model.levels = cb.Array(levels)
    model.programs, model.draws = programs, draws
    model.slots = cb.Array(slots)
    model.dictionary = cb.Array([ord(ch) for s in strings for ch in s])
    model.lengths = cb.Array([len(s) for s in strings])
    return columns
