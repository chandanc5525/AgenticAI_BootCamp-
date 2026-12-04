"""Session 03 - Delegation and shared state (the "blackboard" pattern).

    Shared state (blackboard) - one place where all agents read and write facts
    Delegation                - an agent that cannot do something itself hands a
                                sub-task to another agent through a message queue
Example: planning a team offsite. The planner delegates budget and venue
questions to specialists, who write their answers on the blackboard.
Run: python main.py
"""

from collections import deque
from dataclasses import dataclass, field


@dataclass
class Message:
    sender: str
    receiver: str
    task: str


@dataclass
class Blackboard:
    facts: dict = field(default_factory=dict)
    history: list = field(default_factory=list)

    def write(self, agent: str, key: str, value) -> None:
        self.facts[key] = value
        self.history.append(f"{agent} wrote {key} = {value}")


class Agent:
    skills: set[str] = set()

    def __init__(self, name: str, board: Blackboard, queue: deque) -> None:
        self.name, self.board, self.queue = name, board, queue

    def delegate(self, receiver: str, task: str) -> None:
        print(f"  {self.name} -> {receiver}: {task}")
        self.queue.append(Message(self.name, receiver, task))

    def handle(self, msg: Message) -> None:
        raise NotImplementedError


class Planner(Agent):
    def handle(self, msg: Message) -> None:
        facts = self.board.facts
        if "budget_per_person" not in facts:
            self.delegate("finance", "work out the budget per person")
        elif "venue" not in facts:
            self.delegate("venue", f"find a venue under {facts['budget_per_person']} per person")
        else:
            plan = (f"Offsite for {facts['team_size']} people at {facts['venue']}, "
                    f"{facts['budget_per_person']} rupees each.")
            self.board.write(self.name, "final_plan", plan)


class Finance(Agent):
    def handle(self, msg: Message) -> None:
        per_person = self.board.facts["total_budget"] // self.board.facts["team_size"]
        self.board.write(self.name, "budget_per_person", per_person)
        self.delegate("planner", "budget is ready")


class Venue(Agent):
    VENUES = {"Lonavala Resort": 4500, "City Hotel Hall": 2500, "Goa Beach Villa": 9000}

    def handle(self, msg: Message) -> None:
        limit = self.board.facts["budget_per_person"]
        options = {v: c for v, c in self.VENUES.items() if c <= limit}
        best = max(options, key=options.get) if options else "office cafeteria"
        self.board.write(self.name, "venue", best)
        self.delegate("planner", "venue is ready")


def main() -> None:
    board = Blackboard()
    queue: deque = deque()
    board.write("user", "team_size", 20)
    board.write("user", "total_budget", 100000)

    agents = {"planner": Planner("planner", board, queue),
              "finance": Finance("finance", board, queue),
              "venue": Venue("venue", board, queue)}

    print("Message flow:")
    queue.append(Message("user", "planner", "plan the team offsite"))
    steps = 0
    while queue and "final_plan" not in board.facts and steps < 10:
        msg = queue.popleft()
        agents[msg.receiver].handle(msg)
        steps += 1

    print("\nBlackboard history:")
    for line in board.history:
        print("  -", line)
    print("\nRESULT:", board.facts.get("final_plan", "not finished"))


if __name__ == "__main__":
    main()
