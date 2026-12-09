import pytest


def test_default_passthrough_forwards_the_whole_command(shield):
    shield.spawn("shield_adapter_node")
    shield.wait(lambda: shield.commands.get_subscription_count() == 1, "command subscriber missing")
    shield.send_command()

    status, applied = shield.sample(mode="PASSTHROUGH", veto=False, speed=0.4)
    assert status.lease.zone == ""
    assert applied.header.frame_id == "base_link"
    assert applied.drive.steering_angle_velocity == pytest.approx(0.1)
    assert applied.drive.acceleration == pytest.approx(0.3)
    assert applied.drive.jerk == pytest.approx(0.05)
