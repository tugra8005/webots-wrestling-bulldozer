# Architecture

How the wrestling robot's code is put together. All diagrams are Mermaid text, so they are drawn by GitHub and
can be changed together with the code.

- [The parts](#the-parts)
- [Classes](#classes)
- [One decision, step by step](#one-decision-step-by-step)
- [What the robot is doing](#what-the-robot-is-doing)
- [How the model learns](#how-the-model-learns)
- [Design principles and patterns](#design-principles-and-patterns)

## The parts

Sensing, deciding and acting are separate. The language model sees only text about the situation and answers with
one word; it never touches a sensor or a motor.

```mermaid
flowchart LR
    subgraph webots[Webots]
        sensors[Cameras, sonars,<br/>gyro, accelerometer]
        motors[Joint motors]
    end
    subgraph sense[Sense]
        perception[perception.py<br/>vision.py]
        odometry[odometry.py]
    end
    subgraph think[Decide]
        describe[policy.py<br/>situation as text]
        model[brain.py<br/>language model]
        safety[deciders.py<br/>ring-edge check]
    end
    subgraph act[Act]
        actions[actions.py]
        walk[walk.py]
        getup[getup.py]
    end
    sensors --> perception --> describe
    sensors --> odometry --> describe
    describe -->|prompt| model -->|one word| safety -->|action| actions
    actions -->|walk order| walk --> motors
    sensors -->|fallen?| getup --> motors
```

`wrestler.py` runs this loop. `participant.py` creates the parts and connects them.

## Classes

```mermaid
classDiagram
    direction TB
    class Wrestler {
        +run()
        -decide(t)
        -get_up()
    }
    class Decider {
        <<abstract>>
        +decide(situation, t) Decision
        +restart()
    }
    class DeciderDecorator {
        -inner: Decider
    }
    class Action {
        <<abstract>>
        +order(percept, odometry) Walk
    }
    class FightObserver {
        +message(t, text)
        +activity_changed(t, old, new, odometry)
        +decided(percept, situation, decision, odometry)
    }
    class Perception {
        +look(t) Percept
    }
    class Odometry {
        +turn(rates, seconds)
        +advance(speed, seconds)
        +off_ring(ahead) bool
    }
    class Walker {
        +follow(walk) speed
        +restart()
    }
    class GetUp {
        +fallen() bool
        +run()
    }
    class Brain {
        +decide(situation) word, probabilities
    }

    Wrestler o-- Perception
    Wrestler o-- Odometry
    Wrestler o-- Decider
    Wrestler o-- Action : six, by name
    Wrestler o-- Walker
    Wrestler o-- GetUp
    Wrestler o-- FightObserver

    Decider <|-- RuleDecider
    Decider <|-- ModelDecider
    Decider <|-- DeciderDecorator
    DeciderDecorator o-- Decider : wraps
    DeciderDecorator <|-- SafeDecider
    DeciderDecorator <|-- ExploringDecider
    ModelDecider --> Brain

    Action <|-- Attack
    Action <|-- Wait
    Action <|-- Retreat
    Action <|-- Center
    Action <|-- Search
    Action <|-- Patrol

    FightObserver <|-- ConsolePrinter
    FightObserver <|-- GameRecorder
    FightObserver <|-- Observers
    Observers o-- FightObserver : passes on to
```

## One decision, step by step

This happens every fourth control step, 25 times per simulated second. In the steps between, the robot keeps
following the last walk order.

```mermaid
sequenceDiagram
    participant W as Wrestler
    participant P as Perception
    participant S as SafeDecider
    participant M as ModelDecider
    participant B as Brain
    participant O as Observers
    participant A as Action
    participant L as Walker

    W->>P: look(t)
    P-->>W: Percept
    W->>W: describe(percept, odometry)
    W->>S: decide(situation, t)
    S->>M: decide(situation, t)
    M->>B: decide(situation)
    alt situation seen before
        B-->>M: answer from the cache
    else new situation
        B->>B: text to tokens, one forward pass
        B-->>M: most likely word, probabilities
    end
    M-->>S: Decision
    S->>S: would it leave the ring?
    S-->>W: Decision, corrected if needed
    W->>O: decided(...)
    W->>A: order(percept, odometry)
    A-->>W: Walk
    loop every control step
        W->>L: follow(walk)
        L-->>W: speed, for the odometry
    end
```

## What the robot is doing

`Fighting` is where the language model decides: any of its six actions can follow any other. Falling and getting
up are handled by code.

```mermaid
stateDiagram-v2
    [*] --> Starting
    Starting --> Fighting : after 0.3 s
    state Fighting {
        [*] --> attack
        attack --> Chosen
        state "next action, chosen by the model" as Chosen
        Chosen --> attack
        Chosen --> retreat
        Chosen --> center
        Chosen --> search
        Chosen --> patrol
        Chosen --> wait
        retreat --> Chosen
        center --> Chosen
        search --> Chosen
        patrol --> Chosen
        wait --> Chosen
    }
    Fighting --> GettingUp : accelerometer says fallen
    state GettingUp {
        [*] --> Check
        Check --> RollOver : on a side
        RollOver --> Check
        Check --> PlayMotion : on front or back
        PlayMotion --> Check
        Check --> [*] : upright, or 4 attempts used
    }
    GettingUp --> Fighting : small first steps
    Fighting --> [*] : game over
```

## How the model learns

```mermaid
flowchart LR
    rule[Hand-written rule<br/>policy.py] --> games
    games[Training games with some random actions<br/>tournament.py --explore] --> logs[Decisions and<br/>true positions]
    logs --> learn[Compare actions per situation<br/>learn_from_games.py]
    learn --> lessons[(results/lessons.json)]
    rule --> teacher[Corrected rule]
    lessons --> teacher
    teacher -->|80 % of situations| train[Fine-tune TinyStories-8M<br/>train_brain.py]
    teacher -->|20 %, never trained on| test[Held-out test]
    train --> test --> score[(results/brain_eval.json)]
    train --> check[(checkpoints/brain-wrestling)]
    check --> robot[Robot, brain.py]
```

## Design principles and patterns

| Principle | Where |
|---|---|
| Single responsibility | Sensing, position, deciding, walking, logging and getting up are each a module, and `Wrestler` only coordinates. |
| Open/closed | A new move is a new `Action` class and its word; a new output is a new `FightObserver`. The control loop does not change. |
| Liskov substitution | The rule, the model and any wrapped version of them are used through the same `Decider`, and tests put a fake one in their place. |
| Interface segregation | Small interfaces: an action has one method, and an observer overrides only the events it cares about. |
| Dependency inversion | `Wrestler` is handed its parts and does not create them. Only `participant.py` knows the concrete classes. |

| Pattern | Where | Why it is there |
|---|---|---|
| Strategy | `RuleDecider` / `ModelDecider`; `View` / `Live` / `Movie` in `scripts/match.py` | Change who decides, or how a match is shown, without touching the rest |
| Decorator | `SafeDecider`, `ExploringDecider` | The ring-edge check guards every decider, and exploration exists only in training games |
| Command | `actions.py` | Each word of the model becomes an object that knows how to carry it out |
| Observer, composite | `observers.py` | Debug output and game recording stay out of the control loop |
| Factory | `make_decider`, `make_observers`, `build` | One place reads the settings and chooses the classes |
| Adapter | `ModelDecider` | Fits `Brain`, which knows nothing about time or games, to the `Decider` interface |

`controllers/utils/` is the competition's template and stays as it came.

`tests/scripted_fight.json` was recorded with the code before this refactoring. The test
`test_same_behaviour_as_before_the_refactoring` replays that fight and compares every decision and a sample of the
joint angles.
