# WISDEM 3.19.0 and RAFT 1.3.2: installed dependencies and code changes

## 1. WISDEM installed dependencies

Python packages required by WISDEM 3.19.0 (conda-forge), as installed in the `qbweiscm2-env` environment (Python 3.12).

| Package | Installed version | Source |
|---|---|---|
| dearpygui | 2.1.0 | pip |
| jsonschema | 4.25.1 | conda-forge |
| marmot-agents | 0.2.5 | pip |
| matplotlib | 3.10.6 | conda-forge |
| moorpy | 1.1.0 | conda-forge |
| nlopt | 2.10.0 | conda-forge |
| numpy | 1.26.4 | conda-forge |
| openmdao | 3.40.0 | conda-forge |
| openpyxl | 3.1.5 | conda-forge |
| pandas | 2.3.2 | conda-forge |
| pydoe3 | 1.3.0 | conda-forge |
| pytest | 8.4.2 | conda-forge |
| python-benedict | 0.33.1 | pip |
| pyyaml | 6.0.2 | conda-forge |
| ruamel.yaml | 0.18.15 | conda-forge |
| scipy | 1.16.1 | conda-forge |
| simpy | 4.1.1 | conda-forge |
| sortedcontainers | 2.4.0 | conda-forge |
| statsmodels | 0.14.5 | conda-forge |

## 2. WISDEM code changes marked with `# va gt`

File paths are relative to the `wisdem` package folder. Line numbers refer to the modified files and include the `# va gt` markers.

### `floatingse/mooring.py`

#### Lines 138–142

Adds three outputs: the cost of a single mooring line, and the cost and mass of a single anchor.

```python
# va gt
self.add_output("line_cost", 0.0, units="USD")
self.add_output("anchor_line_cost", 0.0, units="USD",desc='cost of a single anchor per line')
self.add_output("anchor_line_mass", 0.0, units="kg",desc='mass of a single anchor per line')
# va gt
```

#### Lines 288–293

Checks the anchor depth on the z coordinate (`r[2]`) instead of x (`r[0]`), and reads the forces from the anchor point (`k + n_attach`) instead of point `k`.

```python
# va gt
# if np.abs(ms.pointList[k + n_attach].r[0] + water_depth) < 0.1:
if np.abs(ms.pointList[k + n_attach].r[2] + water_depth) < 0.1:
    # F_anch[k, :] = ms.pointList[k].getForces()
    F_anch[k, :] = ms.pointList[k + n_attach].getForces()
# va gt
```

#### Lines 345–352

Sizes the anchor from the minimum breaking load (MBL) of the line instead of the computed anchor loads `fx` and `fz`.
The anchor mass is now calculated with `getAnchorMass` instead of being set to 0.

```python
# va gt
# anchor_rate, _, _ = props.getAnchorProps(fx, fz, type=anchor_type.replace("_", "-"))
line_mat_temp=self.options["options"]["line_material"][0]
MBL_temp=props.getLineProps(1e3 * d, type=line_mat_temp).MBL
anchor_rate, _, _ = props.getAnchorProps(MBL_temp, MBL_temp, type=anchor_type.replace("_", "-"))
# anchor_mass = 0.0  # TODO
_, anchor_mass,_= props.getAnchorMass( uhc_mode = False, fx=MBL_temp, fz=MBL_temp, anchor=anchor_type.replace("_", "-"))
# va gt
```

#### Lines 373–377

Stores the cost of a single line in `line_cost`, then multiplies it by the number of lines to get the total.

```python
# va gt
line_cost = cost_rate * L_mooring
legs_total = n_lines * line_cost
# legs_total = n_lines * cost_rate * L_mooring
# va gt
```

#### Lines 384–388

Assigns the values of the three new outputs declared at lines 138–142.

```python
# va gt
outputs["line_cost"] = line_cost
outputs["anchor_line_cost"] = anchor_rate
outputs["anchor_line_mass"] = anchor_mass
# va gt
```

### `glue_code/gc_LoadInputs.py`

#### Lines 27–33

Adds `"OPEX"` to the list of modules whose top-level modeling options are copied into the `WISDEM` options.

```python
# va gt
# modules = ["RotorSE", "DriveSE", "GeneratorSE", "TowerSE", "FixedBottomSE", "FloatingSE", "Loading", "BOS"]
modules = ["RotorSE", "DriveSE", "GeneratorSE", "TowerSE", "FixedBottomSE", "FloatingSE", "Loading", "BOS", "OPEX"]
for m in modules:
    if m in self.modeling_options:
        self.modeling_options["WISDEM"][m].update(self.modeling_options[m])
# va gt
```

### `glue_code/gc_WT_DataStruc.py`

#### Lines 60–62

Adds the `V_mean` output (site mean wind speed) to the environment variables.

```python
# va gt
env_ivc.add_output("V_mean", val=0.4, desc="Site weibull V mean")
# va gt
```

### `glue_code/gc_WT_InitModel.py`

#### Lines 1411–1413

Assigns `V_mean` from the environment inputs to the new `env.V_mean` variable.

```python
# va gt
wt_opt["env.V_mean"] = environment["V_mean"]
# va gt
```

### `glue_code/glue_code.py`

#### Lines 986–989

Connects the single-line and single-anchor costs computed by FloatingSE to the ORBIT mooring cost inputs (floating case).

```python
# va gt
self.connect("floatingse.line_cost","orbit.mooring_line_cost", src_indices=[0])
self.connect("floatingse.anchor_line_cost", "orbit.mooring_anchor_cost", src_indices=[0])
# va gt
```

### `inputs/modeling_schema.yaml`

#### Lines 345–351

Adds the `OPEX` section, with its `flag` option, to the modeling options schema.

```yaml
# va gt
OPEX:
    type: object
    default: {}
    properties:
        flag: *flag
# va gt
```

### `orbit/api/wisdem.py`

#### Lines 15–17

Imports NumPy, used to declare the `capex_breakdown` output array.

```python
# va gt
import numpy as np
# va gt
```

#### Lines 464–465

Updates the description of the `bos_capex` output.

```python
#desc="Total BOS CAPEX not including commissioning or decommissioning.",  # noqa: E501
desc="Sum of system and installation capex",  # va gt
```

#### Lines 467–482

Adds the `soft_capex` and `project_capex` outputs.

```python
# va gt
self.add_output(
    "soft_capex",
    0.0,
    units="USD",
    desc="Project costs associated with commissioning, decommissioning and financing",
)
self.add_output(
    "project_capex",
    0.0,
    units="USD",
    desc="costs associated with the lease area, "+
    "the development of the construction operations plan,"+
    "and any environmental review and other upfront project costs."
)
# va gt
```

#### Lines 487–488

Updates the description of the `total_capex` output.

```python
#desc="Total BOS CAPEX including commissioning and decommissioning.",  # noqa: E501
desc="Total capex of bos + soft + project",  # va gt
```

#### Lines 494–495

Updates the description of the `total_capex_kW` output.

```python
#desc="Total BOS CAPEX including commissioning and decommissioning.",  # noqa: E501
desc="Total capex of bos + soft + project per rated project capacity in kW", # va gt
```

#### Lines 509–523

Adds the `system_capex` output and the 13-element `capex_breakdown` output.

```python
# va gt
self.add_output(
    "system_capex",
    0.0,
    units="USD",
    desc=" Orbit system cost.",
)
self.add_output(
    "capex_breakdown",
    np.zeros((13,)),
    units="USD",
    desc=" Orbit cost breakdown",
)

# va gt
```

#### Lines 608–626

Separates the fixed and floating substation settings: the fixed one uses a heavy lift vessel with feeders.
The floating one gets its own `FloatingSubstationInstallation` entry, with a support vessel.

```python
    # va gt
    "oss_install_vessel": "example_heavy_lift_vessel",
    "feeder": "future_feeder",
    "num_feeders": int(discrete_inputs["num_feeders"]),
},
"FloatingSubstationInstallation": {  # floating
    "oss_install_vessel": "example_support_vessel",
    # "oss_install_vessel": (
    # "floating_heavy_lift_vessel"
    # if floating_flag
    # else "example_heavy_lift_vessel"
# ),
# "feeder": (
    # "floating_barge" if floating_flag else "future_feeder"
# ),
# "num_feeders": int(discrete_inputs["num_feeders"]),
},

# va gt
```

#### Lines 652–657

Selects `OffshoreFloatingSubstationDesign` for floating projects and `OffshoreSubstationDesign` otherwise.

```python
# va gt

# "OffshoreSubstationDesign",
"OffshoreFloatingSubstationDesign" if floating_flag else "OffshoreSubstationDesign"

# va gt
```

#### Lines 682–685

Replaces `OffshoreSubstationInstallation` with `FloatingSubstationInstallation` in the floating install phases.

```python
# va gt
# "OffshoreSubstationInstallation": 0,
"FloatingSubstationInstallation": 0,
# va gt
```

#### Lines 811–834

Computes `total_capex` as BOS + soft + project capex, and `total_capex_kW` by dividing it by the plant capacity.
Also assigns the new capex outputs and prints the breakdown category names.

```python
# va gt
# outputs["bos_capex"] = project.bos_capex
# outputs["total_capex"] = project.total_capex
# outputs["total_capex_kW"] = project.total_capex_per_kw
# outputs["installation_time"] = project.installation_time
# outputs["installation_capex"] = project.installation_capex

# The ORBIT version of total_capex includes turbine capex, so we do our own sum of
# the parts here that wisdem doesn't account for
capacity_kW = 1e3 * inputs["turbine_rating"] * discrete_inputs["number_of_turbines"]
outputs["bos_capex"] = project.bos_capex
outputs["total_capex"] = project.total_capex
outputs["total_capex_kW"] = project.total_capex_per_kw
outputs["soft_capex"] = project.soft_capex
outputs["project_capex"] = project.project_capex
outputs["total_capex"] = project.bos_capex + project.soft_capex + project.project_capex
outputs["total_capex_kW"] = outputs["total_capex"] / capacity_kW
outputs["installation_time"] = project.installation_time
outputs["installation_capex"] = project.installation_capex

outputs["system_capex"] = project.system_capex
outputs["capex_breakdown"] = [project.capex_breakdown[x] for x in project.capex_breakdown.keys()]
print([x for x in project.capex_breakdown.keys()])
# va gt
```

#### Lines 836–842

Writes the capex breakdown to the text file `test_orbit_output.dat` in the working directory.

```python
# va gt
fnametemp='test_orbit_output.dat'
with open(fnametemp, 'w+') as f:
    for key, value in project.capex_breakdown.items():
        f.write('%s:%s\n' % (key, value))
f.close()
# va gt
```

### `plant_financese/plant_finance.py`

#### Lines 89–92

Changes the unit of the `plant_aep` output from `USD/kW/h` to `kW*h`.

```python
# va gt
# self.add_output("plant_aep", val=0.0, units="USD/kW/h")
self.add_output("plant_aep", val=0.0, units="kW*h")
# va gt
```

## 3. RAFT code changes marked with `# va gt`

These changes apply to RAFT 1.3.2 (`openraft`, conda-forge). File paths are relative to the `raft` package folder. Line numbers refer to the modified files and include the `# va gt` markers.

### `omdao_raft.py`

#### Lines 66–68

Adds the `rotor_orientation` discrete input, used to set the signs of overhang, shaft tilt and precone.

```python
# va gt
self.add_discrete_input('rotor_orientation', val='upwind', desc='Orientation of rotor relative to wind')
# va gt
```

#### Lines 300–303

Changes the unit of the roll, pitch and yaw statistics from `rad` to `deg`, because RAFT already computes these values in degrees.

```python
# va gt
# myunit = 'rad'
myunit = 'deg'
# va gt
```

#### Lines 422–425

Reverses the sign of the overhang for upwind rotors, to follow the RAFT convention (negative overhang = upwind).

```python
# va gt
#design['turbine']['overhang']      = float(inputs['turbine_overhang'])
design['turbine']['overhang']      = float(inputs['turbine_overhang'])* (-1 if discrete_inputs['rotor_orientation'] == 'upwind' else 1)
# va gt
```

#### Lines 465–470

Reverses the signs of the shaft tilt and precone angles for upwind rotors.

```python
# va gt
#design['turbine']['shaft_tilt'] = float(inputs['tilt'])
design['turbine']['shaft_tilt'] = float(inputs['tilt'])* (-1 if discrete_inputs['rotor_orientation'] == 'upwind' else 1)
#design['turbine']['precone']    = float(inputs['precone'])
design['turbine']['precone']    = float(inputs['precone'])* (-1 if discrete_inputs['rotor_orientation'] == 'upwind' else 1)
# va gt
```

### `raft_model.py`

#### Lines 1721–1724

Passes the turbine tilt to `runCCBlade` as `tilt`. The original argument, `ptfm_pitch`, is not accepted by that function and raises an error.

```python
# va gt
# loads, derivs = self.fowtList[nfowt].rotorList[nrotor].runCCBlade(uhub,  ptfm_pitch=turbine_tilt, )
loads, derivs = self.fowtList[nfowt].rotorList[nrotor].runCCBlade(uhub, tilt=turbine_tilt )
# va gt
```
