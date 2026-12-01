"""Test MUSA stream behavior that does not require an active kernel."""

# pylint: disable=missing-function-docstring

from torch_musa.core import stream as stream_module


class _FakeEvent:
    def __init__(self, completed=False):
        self.completed = completed
        self.recorded_stream = None

    def query(self):
        return self.completed

    def record(self, stream):
        self.recorded_stream = stream


class _FakeProducer:
    def __init__(self, event):
        self.event = event

    def record_event(self):
        return self.event


class _FakeConsumer:
    device_type = 1
    device_index = 0
    stream_id = 1

    def __init__(self):
        self.waited_events = []

    def wait_event(self, event):
        self.waited_events.append(event)


def test_wait_stream_event_lifetime(monkeypatch):
    producer_event = _FakeEvent()
    producer = _FakeProducer(producer_event)
    consumer = _FakeConsumer()
    completion_event = _FakeEvent()
    monkeypatch.setattr(stream_module, "Event", lambda: completion_event)

    key = stream_module._stream_wait_key(consumer)
    stream_module._stream_wait_states.pop(key, None)
    try:
        stream_module.Stream.wait_stream(consumer, producer)

        state = stream_module._stream_wait_states[key]
        assert consumer.waited_events == [producer_event]
        assert completion_event.recorded_stream is consumer
        assert len(state.events) == 1
        assert state.events[0] is producer_event

        completion_event.completed = True
        next_producer_event = _FakeEvent()
        stream_module.Stream.wait_stream(consumer, _FakeProducer(next_producer_event))

        assert len(state.events) == 1
        assert state.events[0] is next_producer_event
        assert completion_event.recorded_stream is consumer
    finally:
        stream_module._stream_wait_states.pop(key, None)
