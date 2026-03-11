# run_local.py
from arc_agi import Arcade, OperationMode
from agents.my_awesome_agent import MyAwesomeAgent


def main() -> None:
    arc = Arcade()

    env = arc.make("ls20", render_mode="terminal", save_recording=True)
    if env is None:
        raise RuntimeError("Failed to create local environment")

    # Make sure the environment has a current observation before Agent.main() starts.
    env.reset()

    agent = MyAwesomeAgent(
        card_id="",
        game_id="ls20",
        agent_name="myawesomeagent",
        ROOT_URL="",
        record=True,
        arc_env=env,
        tags=["local"],
    )

    agent.main()

    scorecard = arc.close_scorecard()
    if scorecard:
        print(scorecard.model_dump_json(indent=2))


if __name__ == "__main__":
    main()