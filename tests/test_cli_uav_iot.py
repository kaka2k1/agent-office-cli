"""Tests for v0.2.2 UAV & IoT engineering support (repo_map, safe bash, built-in skills)."""
from __future__ import annotations

from pathlib import Path

from orchestrator.cli_repomap import _c_cpp_symbols, build_repo_map, detect_uav_iot_stack
from orchestrator.cli_skills import (
    BUILTIN_DOMAIN_SKILLS,
    discover_skills,
    list_builtin_skills,
    load_skill,
)
from orchestrator.cli_tools import classify_bash_permission


def test_c_cpp_symbols_extracts_classes_structs_and_functions(tmp_path: Path) -> None:
    src = tmp_path / "flight_ctrl.cpp"
    src.write_text(
        """
#include <stdint.h>

class PidController {
public:
    float update(float err);
};

struct ImuSample {
    float ax;
};

enum FlightMode {
    DISARMED = 0,
    HOLD = 1,
};

void compute_attitude(float dt) {
    if (dt <= 0.0f) {
        return;
    }
    for (int i = 0; i < 3; ++i) {
        while (false) {}
    }
}
""",
        encoding="utf-8",
    )
    syms = _c_cpp_symbols(src)
    assert "class PidController" in syms
    assert "struct ImuSample" in syms
    assert "enum FlightMode" in syms
    assert "fn compute_attitude" in syms
    assert not any(s in {"fn if", "fn for", "fn while", "fn switch"} for s in syms)


def test_c_cpp_symbols_on_arduino_ino(tmp_path: Path) -> None:
    ino = tmp_path / "sensor_node.ino"
    ino.write_text(
        """
void setup() {
    Serial.begin(115200);
}
void loop() {
    delay(100);
}
""",
        encoding="utf-8",
    )
    syms = _c_cpp_symbols(ino)
    assert "fn setup" in syms
    assert "fn loop" in syms


def test_detect_uav_iot_stacks_and_repo_map(tmp_path: Path) -> None:
    # PlatformIO + Arduino + KiCad repo
    (tmp_path / "platformio.ini").write_text("[env:esp32dev]\nplatform = espressif32\n", encoding="utf-8")
    (tmp_path / "blink.ino").write_text("void setup() {}\nvoid loop() {}\n", encoding="utf-8")
    (tmp_path / "carrier.kicad_pro").write_text("{}", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.cpp").write_text("class MqttClient {};\nvoid publish_telemetry() {}\n", encoding="utf-8")

    det = detect_uav_iot_stack(tmp_path)
    assert "platformio" in det["stacks"]
    assert "arduino" in det["stacks"]
    assert "kicad" in det["stacks"]
    assert "pio run" in det["recommended_checks"]

    rmap = build_repo_map(tmp_path)
    assert rmap["ok"] is True
    assert "platformio" in rmap["uav_iot_stacks"]
    assert "class MqttClient" in rmap["map"]
    assert "fn setup" in rmap["map"]


def test_detect_ros2_and_px4_stacks(tmp_path: Path) -> None:
    (tmp_path / "package.xml").write_text("<package><name>uav_nav</name></package>\n", encoding="utf-8")
    (tmp_path / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.10)\n", encoding="utf-8")
    (tmp_path / "Tools" / "autotest").mkdir(parents=True)

    det = detect_uav_iot_stack(tmp_path)
    assert "ros2" in det["stacks"]
    assert "px4-ardupilot" in det["stacks"]
    assert "colcon build" in det["recommended_checks"]


def test_detect_esp_idf_stack(tmp_path: Path) -> None:
    (tmp_path / "sdkconfig").write_text("CONFIG_IDF_TARGET_ESP32=y\n", encoding="utf-8")
    det = detect_uav_iot_stack(tmp_path)
    assert "esp-idf" in det["stacks"]
    assert "idf.py build" in det["recommended_checks"]


def test_safe_uav_iot_bash_permissions(tmp_path: Path) -> None:
    # Safe local build / check commands should be auto-allowed
    for cmd in (
        "pio run",
        "pio run -e esp32dev",
        "pio test",
        "pio check",
        "idf.py build",
        "arduino-cli compile --fqbn esp32:esp32:esp32 .",
        "colcon build --symlink-install",
        "colcon test",
        "cmake --build build",
        "kicad-cli --version",
        "kicad-cli erc board.kicad_sch",
        "kicad-cli drc board.kicad_pcb",
    ):
        decision, _ = classify_bash_permission(cmd, tmp_path)
        assert decision == "allow", f"Expected allow for {cmd!r}, got {decision!r}"

    # Hardware-flashing / erasing commands must NOT be auto-allowed
    for risky in (
        "pio run -t upload",
        "pio run --target upload",
        "pio run -t erase",
        "idf.py flash",
        "idf.py -p /dev/ttyUSB0 flash",
        "esptool.py write_flash 0x1000 fw.bin",
    ):
        decision, _ = classify_bash_permission(risky, tmp_path)
        assert decision != "allow", f"Risky command must not be auto-allowed: {risky!r}"


def test_builtin_uav_iot_skills_auto_discovered_by_stack(tmp_path: Path) -> None:
    # Plain empty repo -> no built-in domain skills injected
    plain = tmp_path / "plain_py"
    plain.mkdir()
    (plain / "app.py").write_text("def hi(): pass\n", encoding="utf-8")
    assert discover_skills(plain, user_skills_dir=tmp_path / "no_user_skills") == []

    # IoT repo -> auto-discovers iot-embedded-firmware
    iot_repo = tmp_path / "esp_proj"
    iot_repo.mkdir()
    (iot_repo / "platformio.ini").write_text("[env:esp32]\n", encoding="utf-8")
    iot_skills = discover_skills(iot_repo, user_skills_dir=tmp_path / "no_user_skills")
    assert [s.name for s in iot_skills] == ["iot-embedded-firmware"]
    body = load_skill(iot_skills, "iot-embedded-firmware")
    assert "PlatformIO" in body and "pio run" in body

    # UAV repo -> auto-discovers uav-px4-ros2
    uav_repo = tmp_path / "ros_uav"
    uav_repo.mkdir()
    (uav_repo / "package.xml").write_text("<package/>\n", encoding="utf-8")
    (uav_repo / "CMakeLists.txt").write_text("project(uav)\n", encoding="utf-8")
    uav_skills = discover_skills(uav_repo, user_skills_dir=tmp_path / "no_user_skills")
    assert [s.name for s in uav_skills] == ["uav-px4-ros2"]
    uav_body = load_skill(uav_skills, "uav-px4-ros2")
    assert "SITL" in uav_body

    # Repo-local skill overrides built-in of the same name
    override_dir = iot_repo / ".agents" / "skills" / "iot-embedded-firmware"
    override_dir.mkdir(parents=True)
    (override_dir / "SKILL.md").write_text(
        "---\nname: iot-embedded-firmware\ndescription: Custom board override\n---\nUse custom STM32 flow.\n",
        encoding="utf-8",
    )
    overridden = discover_skills(iot_repo, user_skills_dir=tmp_path / "no_user_skills")
    assert len(overridden) == 1
    assert overridden[0].description == "Custom board override"
    assert "custom STM32 flow" in load_skill(overridden, "iot-embedded-firmware")

    # list_builtin_skills exposes all packaged built-ins
    assert {s.name for s in list_builtin_skills()} == set(BUILTIN_DOMAIN_SKILLS.keys())
