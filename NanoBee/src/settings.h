#pragma once
#include <Arduino.h>
#include "config.h"

// sensorless: no switch; drive into the mechanical hard stop (the motor skips steps there).
enum HomingMode : uint8_t { HOME_NONE, HOME_EDGE, HOME_CENTER, HOME_SENSORLESS };

// Runtime-tunable settings, loaded from /config.yaml on LittleFS.
struct Settings {
    // wifi
    bool   wifiSta  = false;  // false = own access point
    String ssid     = "NanoBee";
    String password = "nanobee123";  // AP needs >= 8 chars, empty = open
    String hostname = "nanobee";

    // motion (steps, steps/s, steps/s^2)
    float    defaultSpeed = 1000;
    float    defaultAccel = 2000;
    float    minSpeed     = 100;  // start/stop speed
    uint32_t jogTimeoutMs = 500;  // 0 = off
    bool     blend        = true;  // T segments run back to back without stopping
    uint32_t idleTimeoutMs = 5000;  // power off joints with idle_disable after this long at rest, 0 = never

    // joints
    float      stepsPerDeg[NUM_JOINTS] = { 17.7778, 17.7778, 17.7778, 17.7778, 17.7778 };
    float      maxSpeed[NUM_JOINTS]  = { 5000, 5000, 5000, 5000, 5000 };
    float      maxAccel[NUM_JOINTS]  = { 10000, 10000, 10000, 10000, 10000 };
    bool       dirInvert[NUM_JOINTS] = { false, false, false, false, false };
    bool       idleDisable[NUM_JOINTS] = { false, false, false, false, false };  // driver off when idle
    int8_t     homingDir[NUM_JOINTS] = { -1, -1, -1, -1, -1 };
    HomingMode homing[NUM_JOINTS]    = { HOME_NONE, HOME_NONE, HOME_NONE, HOME_NONE, HOME_NONE };
    float      homeOffsetDeg[NUM_JOINTS] = { 0, 0, 0, 0, 0 };  // position assigned at the home reference
    float      jointHomingSpeed[NUM_JOINTS]     = { 0, 0, 0, 0, 0 };  // steps/s, 0 = homing.speed
    float      jointHomingMaxTravelDeg[NUM_JOINTS] = { 0, 0, 0, 0, 0 };  // degrees, 0 = homing.max_travel
    // sensorless homing: speed into the hard stop (steps/s, 0 = homing speed / 5) and the distance
    // driven toward it (degrees, 0 = homing_max_travel); must exceed the travel from any pose to the stop.
    float      sensorlessSpeed[NUM_JOINTS]     = { 0, 0, 0, 0, 0 };
    float      sensorlessTravelDeg[NUM_JOINTS] = { 0, 0, 0, 0, 0 };
    bool       softLimits = true;  // active per joint once it is referenced (homed or Z)
    float      minDeg[NUM_JOINTS] = { -180, -180, -180, -180, -180 };
    float      maxDeg[NUM_JOINTS] = { 180, 180, 180, 180, 180 };

    // homing
    bool    homingEnabled   = true;
    float   homingSpeed     = 500;
    float   homingAccel     = 2000;
    int32_t homingBackoff   = 200;
    float   homingMaxTravelDeg = 400;

    bool endstopActiveLow = true;  // matches stock MKS Marlin config
};

extern Settings cfg;

namespace SettingsStore {

void begin();  // mount LittleFS and load /config.yaml if present

// Parses YAML into `out` (starting from current values). On failure returns false and sets err.
bool   parse(const String& yaml, Settings& out, String& err);
String toYaml(const Settings& s);

String currentYaml();  // file contents, or generated from cfg if there is no file
String effectiveYaml();  // values in use (generated from cfg), what hosts should parse
bool   save(const String& yaml, String& err);  // validate, store and apply

}  // namespace SettingsStore
