# Varmestyring

A **Home Assistant custom integration (HACS)** that stabilizes indoor temperature for **Vaillant heat pumps (VR 921 via `myVAILLANT`)** in Denmark by combining:

1. **DMI HARMONIE DINI weather forecasts** (`opendataapi.dmi.dk`, keyless) — proactive pre-heating ahead of cold fronts, solar gain backoff on sunny days, and wind-chill compensation.
2. **Home Assistant indoor temperature sensors** — multi-sensor aggregation with outlier protection and a deadband PI feedback loop (with anti-windup and fast opposing-sign unwind).
3. **Danish electricity spot prices (`DK1` / `DK2`)** via **Energi Data Service** (`DayAheadPrices`, 15-minute resolution aggregated to hourly averages, keyless) — gentle thermal-mass pre-heating during cheap hours and coasting during peak hours, with strict indoor comfort guardrails.
4. **Vaillant VR 921 cloud & compressor protection** — configurable write rate limiting (default 30 min), quantized steps (`0.5 °C` or `0.05` curve), and an initial **Dry Run (Shadow Mode)** so you can observe recommendations before enabling live control.

---

## How It Works

Each 15-minute cycle, Varmestyring computes a total offset around your desired indoor temperature:

$$\Delta T_{\text{total}} = \text{clamp}\!\left(\Delta T_{\text{PI}} + \Delta T_{\text{forecast}} + \Delta T_{\text{solar}} + \Delta T_{\text{wind}} + \Delta T_{\text{price}},\; -\Delta_{\max},\; +\Delta_{\max}\right)$$

- **PI Feedback ($\Delta T_{\text{PI}}$)**: Corrects steady-state drift using your Home Assistant room temperature sensor(s). If 3+ sensors are selected, obvious single-room outliers (e.g., an open window) are filtered out.
- **DMI Outdoor Trend ($\Delta T_{\text{forecast}}$)**: Uses DMI's HARMONIE DINI 2 km model over your emitter's thermal lookahead horizon (`5 h` default for mixed underfloor + radiators, `8 h` for pure underfloor, `3 h` for radiators). Uses the *predicted temperature change* so it works harmoniously with Vaillant's built-in outdoor weather sensor instead of double-compensating.
- **DMI Solar Gain ($\Delta T_{\text{solar}}$)**: Backs off heating proactively ahead of strong solar radiation to prevent sunny-afternoon overheating.
- **DMI Wind Chill ($\Delta T_{\text{wind}}$)**: Adds gentle extra heating during strong winds when it is cold outside.
- **Spot Price Shifting ($\Delta T_{\text{price}}$)**: Shifts heat into cheap hours and coasts during peak hours (e.g. 17:00–20:00), automatically tapering to `0` whenever indoor temperature approaches your configured **Comfort Band** (`±0.8 °C` default).

---

## Installation

### Option A: Manual copy (fastest for local testing)
1. Copy `custom_components/varmestyring` into your Home Assistant config directory:
   ```text
   <HA config>/custom_components/varmestyring/
   ```
2. Restart Home Assistant.
3. Go to **Settings → Devices & Services → Add Integration** and search for **Varmestyring**.

### Option B: HACS (Custom Repository)
1. Push this repository to GitHub.
2. In Home Assistant, open **HACS → ⋮ → Custom repositories**.
3. Add your repository URL with category **Integration**, install **Varmestyring**, and restart Home Assistant.
4. Add the integration under **Settings → Devices & Services**.

---

## Recommended Setup for Mixed Underfloor + Radiators (Vaillant VR 921)

1. **Single Vaillant Zone**: Add one Varmestyring entry with:
   - **Control mode**: `Zone Climate Setpoint` (select your `myVAILLANT` `climate.*` entity)
   - **Heating System Type**: `Mixed Underfloor + Radiators (5h lookahead)`
   - **Indoor Temperature Sensor(s)**: Select your primary living-area / reference room sensor(s)
   - **Measured Outdoor Temperature Sensor** *(optional)*: Select your Vaillant outdoor temperature sensor
   - **Price Area**: `DK1` (West of Great Belt) or `DK2` (East of Great Belt)
2. **Two Separate Vaillant Circuits/Zones** (one for underfloor, one for radiators): Simply add **two** Varmestyring entries — one with the `Underfloor Heating (8h)` profile and one with the `Radiators (3h)` profile!
3. **Dry Run First**: New entries start with **Dry run (shadow mode)** turned **ON**. Watch `Recommended setpoint` and the offset sensors for 24 hours, then turn **Dry run** **OFF** to let Varmestyring control your VR 921 automatically.

> **Tip for Vaillant VRC 720 / sensoCOMFORT**: Make sure the Vaillant zone is set to **Manual** or **Active/Heating** mode (not `off`) and leave Vaillant's own weather curve reasonably close to your house's baseline. Varmestyring smoothly nudges the zone setpoint (or curve) without fighting Vaillant's inverter modulation.

---

## Example Home Assistant Dashboard Card

```yaml
type: vertical-stack
cards:
  - type: entities
    title: Varmestyring
    entities:
      - entity: number.varmestyring_target_indoor_temperature
      - entity: sensor.varmestyring_indoor_temperature
      - entity: sensor.varmestyring_recommended_setpoint
      - entity: sensor.varmestyring_applied_vaillant_setpoint
      - entity: switch.varmestyring_active_control
      - entity: switch.varmestyring_dry_run_shadow_mode
      - entity: switch.varmestyring_spot_price_optimization
      - entity: button.varmestyring_recalculate_now
  - type: history-graph
    title: Control Offsets (°C)
    hours_to_show: 48
    entities:
      - entity: sensor.varmestyring_total_offset
      - entity: sensor.varmestyring_pi_feedback_offset
      - entity: sensor.varmestyring_dmi_weather_offset
      - entity: sensor.varmestyring_spot_price_offset
```

---

## Running Tests Locally

```bash
pytest -v
```
