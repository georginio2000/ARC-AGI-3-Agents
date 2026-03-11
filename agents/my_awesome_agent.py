"""
BlindSquirrel (exploration-only)

This file keeps ONLY the state-graph exploration / transition logging logic.

Removed:
- All scoring/value/rweight logic
- Milestones, action counters, model training, and action-value estimation

Behavior:
- Builds a graph of unique states (by game_id + current grid frame)
- Records observed transitions state --action--> next_state
- Chooses actions to explore: untried valid actions first, else random valid
"""

#########################################################################################################################################################################
# CONFIG
#########################################################################################################################################################################

AGENT_MAX_ACTIONS = 50000
AGENT_LOOP_SLEEP = 0.1

#########################################################################################################################################################################
# IMPORTS
#########################################################################################################################################################################

from .agent import Agent
from .structs import GameAction, GameState

import random
import sys
import time
from collections import deque  # (kept available for optional future exploration extensions)

import numpy as np
import scipy

sys.setrecursionlimit(2000)

#########################################################################################################################################################################
# AGENT
#########################################################################################################################################################################


class MyAwesomeAgent(Agent):
    """
    Exploration-only agent:
    - constructs a state graph from frames
    - records transitions
    - explores by preferring untried valid actions
    """

    MAX_ACTIONS: int = AGENT_MAX_ACTIONS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prev_state = None
        self.prev_action = None
        self.graph = None
        self.current_state = None

    def process_latest_frame(self, latest_frame):
        time.sleep(AGENT_LOOP_SLEEP)

        # Always accept these states without asserting.
        if latest_frame.state is GameState.NOT_PLAYED:
            # fresh start / reset
            self.prev_state = None
            self.prev_action = None
            self.graph = None
            self.current_state = None
            return

        if latest_frame.state is GameState.GAME_OVER:
            return

        # Only now it should be a playable frame
        if latest_frame.state not in (GameState.NOT_FINISHED, GameState.WIN):
            print("Unexpected state:", latest_frame.state, type(latest_frame.state), repr(latest_frame.state))
            return  # or raise RuntimeError if you prefer hard fail

        if self.graph is None:
            self.graph = StateGraph()
            self.current_state = self.graph.get_state(latest_frame)
            self.graph.add_init_state(self.current_state)
            return

        self.current_state = self.graph.get_state(latest_frame)

        if self.prev_state is not None and self.prev_action is not None:
            self.graph.update(self.prev_state, self.prev_action, self.current_state)

            
    def is_done(self, frames, latest_frame):
        self.process_latest_frame(latest_frame)
        return latest_frame.state is GameState.WIN

    def choose_action(self, frames, latest_frame):
        # ensure current_state / graph are up to date even if engine calls choose_action first
        self.process_latest_frame(latest_frame)

        if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
            return GameAction.RESET

        action_idx = self.get_exploration_action(self.current_state)
        action_obj = self.current_state.get_action_obj(action_idx)
        self.prev_state = self.current_state
        self.prev_action = action_idx
        return action_obj
        
    @staticmethod
    def get_exploration_action(state):
        """
        Prefer untried valid actions from this state; otherwise pick randomly among valid actions.
        """
        valid_actions = [a for a, v in state.action_valid.items() if v == 1]
        if not valid_actions:
            print("Warning: No valid actions", state.game_id)
            return random.randint(0, state.num_actions - 1)

        untried = [a for a in valid_actions if a not in state.future_states]
        if untried:
            return random.choice(untried)

        return random.choice(valid_actions)


#########################################################################################################################################################################
# STATE
#########################################################################################################################################################################


class State:
    """
    Graph node representing a unique game configuration.

    Identity:
    - (game_id, frame) only.
      (Score/value removed.)
    """

    def __init__(self, latest_frame):

        self.latest_frame = latest_frame
        self.game_id = latest_frame.game_id

        if latest_frame.state is GameState.NOT_FINISHED:
            # Use the most recent grid as the state identity
            self.frame = tuple(tuple(inner) for inner in latest_frame.frame[-1])
        else:
            # Terminal win marker
            self.frame = "WIN"

        # Transitions
        self.future_states = {}   # action_index -> State
        self.prior_states = []    # list[(State, action_index)]

        # Action space based on detected objects + 5 base actions
        self.get_object_data()
        self.num_actions = len(self.object_data) + 5

        # Validity mask for actions in this state
        self.action_valid = {i: 1 for i in range(self.num_actions)}

        # Base actions 1..5
        if GameAction.ACTION1 not in latest_frame.available_actions:
            self.action_valid[0] = 0
        if GameAction.ACTION2 not in latest_frame.available_actions:
            self.action_valid[1] = 0
        if GameAction.ACTION3 not in latest_frame.available_actions:
            self.action_valid[2] = 0
        if GameAction.ACTION4 not in latest_frame.available_actions:
            self.action_valid[3] = 0
        if GameAction.ACTION5 not in latest_frame.available_actions:
            self.action_valid[4] = 0

        # Click action (ACTION6) gates object-click actions
        if GameAction.ACTION6 not in latest_frame.available_actions:
            for i in range(len(self.object_data)):
                self.action_valid[i + 5] = 0

    def __eq__(self, other):
        if not isinstance(other, State):
            return NotImplemented
        return (self.game_id, self.frame) == (other.game_id, other.frame)

    def __hash__(self):
        return hash((self.game_id, self.frame))

    def get_object_data(self):
        """
        Extract connected components for each colour in the 16-symbol grid.

        Objects are sorted to define stable click-action indices:
        - higher regularity first
        - then larger area
        - then higher colour index
        - then original discovery order
        """
        if self.frame == "WIN":
            self.object_data = []
            return

        grid = np.array(self.frame)
        self.object_data = []
        orig_idx = 0

        for colour in range(16):
            raw_labeled, num_features = scipy.ndimage.label((grid == colour))
            slices = scipy.ndimage.find_objects(raw_labeled)

            for i, slc in enumerate(slices):
                if slc is None:
                    continue

                mask = (raw_labeled[slc] == (i + 1))
                area = int(np.sum(mask))

                h = slc[0].stop - slc[0].start
                w = slc[1].stop - slc[1].start
                bbox_area = int(h * w)

                # avoid division-by-zero, though bbox_area should be >= area >= 1
                regularity = float(area / bbox_area) if bbox_area > 0 else 0.0
                size = float(bbox_area / (64 * 64))

                ys, xs = np.nonzero(mask)
                y_centroid = float(ys.mean() + slc[0].start) if len(ys) else float(slc[0].start)
                x_centroid = float(xs.mean() + slc[1].start) if len(xs) else float(slc[1].start)

                self.object_data.append(
                    {
                        "orig_idx": orig_idx,
                        "colour": colour,
                        "slice": slc,
                        "mask": mask,
                        "area": area,
                        "bbox_area": bbox_area,
                        "size": size,
                        "regularity": regularity,
                        "y_centroid": y_centroid,
                        "x_centroid": x_centroid,
                    }
                )
                orig_idx += 1

        self.object_data.sort(
            key=lambda obj: (-obj["regularity"], -obj["area"], -obj["colour"], obj["orig_idx"])
        )

    def get_action_obj(self, action):
        """
        Map action index -> GameAction object.
        Indices:
        - 0..4 map to ACTION1..ACTION5
        - 5.. map to ACTION6 clicks on detected objects
        """
        if action == 0:
            return GameAction.ACTION1
        if action == 1:
            return GameAction.ACTION2
        if action == 2:
            return GameAction.ACTION3
        if action == 3:
            return GameAction.ACTION4
        if action == 4:
            return GameAction.ACTION5
            self.graph.stats()
        return self.get_click_action_obj(action)

    def get_click_action_obj(self, action):
        """
        ACTION6 click within the chosen object's pixel mask.
        """
        obj = self.object_data[action - 5]
        slc = obj["slice"]
        mask = obj["mask"]

        local_coords = np.argwhere(mask)
        if len(local_coords) == 0:
            # Fallback: click top-left of slice if something went weird.
            global_y = slc[0].start
            global_x = slc[1].start
        else:
            idx = np.random.choice(len(local_coords))
            local_y, local_x = local_coords[idx]
            global_y = slc[0].start + int(local_y)
            global_x = slc[1].start + int(local_x)

        new_action = GameAction.ACTION6
        new_action.set_data({"x": global_x, "y": global_y})
        return new_action


#########################################################################################################################################################################
# STATE GRAPH
#########################################################################################################################################################################


class StateGraph:
    """
    Deduplicated state graph keyed by State identity (game_id, frame).
    Records observed transitions only.
    """

    def __init__(self):
        self.init_state = None
        self.states = set()
        self.game_id = None

    def get_state(self, latest_frame):
        new_obj = State(latest_frame)
        existing_obj = next((s for s in self.states if s == new_obj), None)
        if existing_obj:
            return existing_obj
        self.states.add(new_obj)
        return new_obj

    def add_init_state(self, state):
        self.init_state = state
        self.game_id = state.game_id

    def update(self, prev_state, action, new_state):
        # Record deterministic transition; warn on divergence.
        if action in prev_state.future_states:
            if prev_state.future_states[action] == new_state:
                return
            print("Warning: Non-deterministic transition (Markov violation?)", prev_state.game_id)

        prev_state.future_states[action] = new_state
        new_state.prior_states.append((prev_state, action))
        
        def stats(self):
            num_states = len(self.states)
            num_edges = sum(len(s.future_states) for s in self.states)

            tried_actions = sum(len(s.future_states) for s in self.states)
            total_actions = sum(s.num_actions for s in self.states)

            print("GRAPH STATS")
            print("states:", num_states)
            print("edges:", num_edges)
            print("actions tried:", tried_actions)
            print("total possible actions:", total_actions)

            if total_actions > 0:
                print("coverage:", tried_actions / total_actions)