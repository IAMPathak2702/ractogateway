# Kafka

The `kafka` module provides typed wrappers for durable event publishing, consuming, stream processing, and immutable audit trails.

## Installation

```bash
pip install ractogateway[kafka]
```

## Publishing Events

```python
from ractogateway.kafka import KafkaProducerClient, KafkaProducerConfig

producer = KafkaProducerClient(
    config=KafkaProducerConfig(bootstrap_servers="localhost:9092")
)

producer.publish("agent.events", {"agent": "research", "status": "ready"})
```

## Consuming Events

```python
from ractogateway.kafka import KafkaConsumerClient, KafkaConsumerConfig

consumer = KafkaConsumerClient(
    config=KafkaConsumerConfig(
        topics=["agent.events"],
        bootstrap_servers="localhost:9092",
        group_id="writer-agent",
    )
)

messages = consumer.poll(timeout_ms=1000)
for msg in messages:
    print(msg.key, msg.value)
```

## Stream Processing

`KafkaStreamProcessor` consumes from one topic, transforms each message, and publishes to another:

```python
from ractogateway.kafka import (
    KafkaConsumerClient,
    KafkaConsumerConfig,
    KafkaProducerClient,
    KafkaProducerConfig,
    KafkaStreamConfig,
    KafkaStreamProcessor,
)

def summarise(batch):
    # Receives a list of KafkaMessage; return one output per message
    # (or None to consume without publishing). Call your LLM kit here.
    return [{"summary": "...", "original": msg.value} for msg in batch]

processor = KafkaStreamProcessor(
    consumer=KafkaConsumerClient(
        config=KafkaConsumerConfig(
            topics=["raw.documents"],
            bootstrap_servers="localhost:9092",
            group_id="summary-processor",
        )
    ),
    producer=KafkaProducerClient(
        config=KafkaProducerConfig(bootstrap_servers="localhost:9092")
    ),
    config=KafkaStreamConfig(batch_size=10),
)

processor.run(summarise, output_topic="processed.summaries")
```

Messages are committed after each batch is handled successfully
(`KafkaStreamConfig(commit_on_success=True)`), so a crash mid-batch means the
batch is read again, not lost.

## Audit Logging

`KafkaAuditLogger` writes immutable prompt/response records to a dedicated audit topic:

```python
from ractogateway.kafka import KafkaAuditLogger

audit = KafkaAuditLogger(producer, topic="ai.audit")

audit.log(
    user_id="u-42",
    model="gpt-4o",
    prompt="Summarize incident report",
    response="Summary …",
)
```

Audit events are stored as `KafkaAuditEvent` Pydantic models with timestamps, making them easy to query and replay.
