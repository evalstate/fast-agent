from fast_agent.integrations.herdr_ancestry import window_anchor
from fast_agent.integrations.herdr_terminals import HerdrTerminal


def test_source_itself_is_owner() -> None:
    root = HerdrTerminal(address="t1")
    assert window_anchor("t1", [root], {"t1"}) == root


def test_walks_nested_parent_chain_to_nearest_owner() -> None:
    grandparent = HerdrTerminal(address="t1")
    parent = HerdrTerminal(address="t2", parent="t1")
    child = HerdrTerminal(address="t3", parent="t2")
    grandchild = HerdrTerminal(address="t4", parent="t3")
    terminals = [grandparent, parent, child, grandchild]

    assert window_anchor("t4", terminals, {"t1", "t2"}) == parent
    assert window_anchor("t4", terminals, {"t1"}) == grandparent


def test_returns_none_when_source_or_owner_missing_from_snapshot() -> None:
    child = HerdrTerminal(address="t2", parent="t1")
    assert window_anchor("t2", [child], {"t1"}) is None
    assert window_anchor("t1", [], {"t1"}) is None
    assert window_anchor("", [child], {"t2"}) is None
    assert window_anchor("t2", [child], set()) is None


def test_returns_none_when_chain_ends_without_owner() -> None:
    root = HerdrTerminal(address="t1")
    child = HerdrTerminal(address="t2", parent="t1")
    assert window_anchor("t2", [root, child], {"t9"}) is None


def test_returns_none_on_cycle_without_owner() -> None:
    self_loop = HerdrTerminal(address="t1", parent="t1")
    assert window_anchor("t1", [self_loop], {"t9"}) is None

    a = HerdrTerminal(address="t2", parent="t3")
    b = HerdrTerminal(address="t3", parent="t2")
    assert window_anchor("t2", [a, b], {"t9"}) is None


def test_owner_inside_cycle_is_returned() -> None:
    a = HerdrTerminal(address="t2", parent="t3")
    b = HerdrTerminal(address="t3", parent="t2")
    assert window_anchor("t2", [a, b], {"t3"}) == b


def test_does_not_match_by_suffix_or_labels() -> None:
    remote_owner = HerdrTerminal(address="box-a/t1", name="t1", where="pane-1")
    other_owner = HerdrTerminal(address="box-b/t1", name="t1", where="pane-1")
    local_child = HerdrTerminal(address="t2", parent="t1", where="pane-1")
    assert window_anchor("t2", [remote_owner, other_owner, local_child], {"box-a/t1"}) is None

    child_wrong_machine = HerdrTerminal(address="box-a/t2", parent="box-b/t1")
    assert (
        window_anchor("box-a/t2", [remote_owner, other_owner, child_wrong_machine], {"box-a/t1"})
        is None
    )
    assert (
        window_anchor("box-a/t2", [remote_owner, other_owner, child_wrong_machine], {"box-b/t1"})
        == other_owner
    )
