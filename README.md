# QBtoWEIS-CM2

**QBtoWEIS-CM2** is an extension of QBtoWEIS with a more detailed cost model. It calculates the fixed charge rate (FCR), the operational expenditure (OPEX) and the wake loss factor within the framework and uses them to compute the levelized cost of energy (LCOE).

## Acknowledgements and Attribution

QBtoWEIS-CM2 is a fork of [QBtoWEIS](https://github.com/RobertBehrensDeLuna/QBtoWEIS), originally developed by Robert Behrens de Luna.

QBtoWEIS builds upon the [WEIS](https://github.com/WISDEM/WEIS) framework developed by the National Laboratory of the Rockies (NLR) and integrates QBlade for floating offshore wind turbine simulations and optimization.

We gratefully acknowledge the original developers and contributors of QBtoWEIS, WEIS, QBlade, FLORIS, WISDEM and RAFT for their contributions to the development of these computational tools.

QBtoWEIS-CM2 extends the original framework through the implementation of an enhanced techno-economic model, including:
- Fixed Charge Rate (FCR) calculation.
- Operational Expenditure (OPEX) estimation.
- Wind farm wake loss estimation using FLORIS.
- Integration of these contributions into the Levelized Cost of Energy (LCOE) calculation.

## QBtoWEIS

[QBtoWEIS](https://github.com/rbehrensdeluna/QBtoWEIS) is a framework that integrates the capabilities of QBlade to expand the design and optimization process for floating offshore wind turbines. By adding computationally highly optimized methods for wake aerodynamics and structural modeling, QBtoWEIS creates an even more versatile and powerful multi-fidelity toolchain, offering greater flexibility in co-design and optimization.

## WEIS

[WEIS](https://github.com/WISDEM/WEIS) is a comprehensive framework developed by the National Laboratory of the Rockies (NLR) that integrates several NLR-developed tools for the design optimization of floating offshore wind turbines. It facilitates aero-servo-hydro-elastic modeling, structural analysis, and control system design, enabling a holistic approach to floating wind turbine development.

## QBlade

[QBlade](https://qblade.org/) is a versatile aero-servo-hydro-elastic simulation tool for wind turbines. It features a highly optimized lifting-line free vortex wake algorithm, which ensures efficient and accurate wake modeling. The underlying structural model implemented in QBlade supports Euler-Bernoulli, Timoshenko and Timoshenko FPM theory, all of which provide computationally efficient structural models. Notably, all three approaches can be associated with similar computational costs, allowing for flexibility in model selection without sacrificing performance.

[QBlade documentation](https://docs.qblade.org/)

## FLORIS

[FLORIS](https://github.com/NatLabRockies/floris) is a controls-focused wind farm simulation software, developed by NLR, that incorporates steady-state engineering wake models into a Python framework. QBtoWEIS-CM2 uses it to estimate the wake loss factor of the wind farm. FLORIS 4.2.1 is installed automatically with the conda environment, so no separate installation is needed.

[FLORIS documentation](https://natlabrockies.github.io/floris/)

## Installation

The installation process is almost identical to that of WEIS:

On laptop and personal computers, installation with [Anaconda](https://www.anaconda.com) is the recommended approach because of the ability to create self-contained environments suitable for testing and analysis. WEIS requires [Anaconda 64-bit](https://www.anaconda.com/distribution/). However, the `conda` command has begun to show its age, and we now recommend the one-for-one replacement with the [Miniforge3 distribution](https://github.com/conda-forge/miniforge?tab=readme-ov-file#miniforge3), which is much more lightweight and more easily solves for the package dependencies. Sometimes, using `mamba` in place of `conda` with this distribution speeds up the installation process. QBtoWEIS-CM2 is currently supported on Linux, Windows Subsystem for Linux (WSL2) and Windows.

The installation instructions below use the environment name, "qbweiscm2-env," but any name is acceptable. For those working behind company firewalls, you may have to change the conda authentication with `conda config --set ssl_verify no`. Proxy servers can also be set with `conda config --set proxy_servers.http http://id:pw@address:port` and `conda config --set proxy_servers.https https://id:pw@address:port`.

1. Clone the repository:
   
        conda config --add channels conda-forge
        git clone https://github.com/gctroise/QBtoWEIS-CM2.git
        cd QBtoWEIS-CM2


2. Create the environment and install the software:

        conda env create --name qbweiscm2-env -f environment.yml
        conda activate qbweiscm2-env
        conda install -y petsc4py mpi4py pyoptsparse     # (Mac / Linux only, sometimes Windows users may need to install mpi4py)
        pip install -e .
     These commands also install the packages required by WEIS. The main ones are listed, with their reference versions, in [weis_dependencies.md](weis_dependencies.md).

3. Apply the required changes to WISDEM and RAFT. QBtoWEIS-CM2 needs modified versions of WISDEM 3.19.0 and RAFT 1.3.2 (`openraft`). Edit the installed files as described in [wisdem_raft_dependencies_and_changes.md](wisdem_raft_dependencies_and_changes.md).

**NOTE:** Activate the environment with `conda activate qbweiscm2-env` every time you use QBtoWEIS-CM2.

## Download and configure QBladeCE

   Download QBladeCE from https://qblade.org/downloads/ and place it in your preferred directory # (Linux/WSL2 & Windows).
   
   install some libraries that are required to run qblade # (Linux/WSL2 only):
       	
        sudo apt-get update -y
        sudo apt-get install -y libqt5opengl5 libqt5xml5 libquadmath0 libglu1-mesa
        
   Make QBladeCE executable
   
        chmod +x run_qblade.sh
        chmod +x QBladeCE_x.y.z # x.y.z should be replaced by the actual version number, e.g. 2.0.9

**NOTE:** QBtoWEIS-CM2 requires QBladeCE/QBladeEE version 2.0.8 or newer (tested up to 2.0.9).

## Instructions for Running Simulations/Optimizations with QBlade

   Before running simulations or optimizations using QBlade within WEIS, you must configure the paths to the necessary shared library files (.dll for Windows or .so for Linux/WSL2) within the `modeling_options.yaml` file of your WEIS problem. For example: `qb_examples/00_run_test/modeling_options.yaml`.

### **Linux/WSL2**
   Specify both `path2qb_libs` and `path2qb_dll` as shown below:

        path2qb_libs: /home/user/qblade/software/QBladeCE_2.0.9/Libraries
        path2qb_dll: /home/user/qblade/software/QBladeCE_2.0.9/libQBladeCE_2.0.9.so.1.0.0

### **Windows**
   On Windows, only "path2qb_dll" has to be specified:

        path2qb_dll: C:\Users\User\QBladeCE_2.0.9\QBladeCE_2.0.9.dll

### **Default Path**
   To avoid modifying the path in every new WEIS problem you can specify your default path in the modeling_schema.yaml:
   
        QBtoWEIS-CM2/weis/inputs/modeling_schema.yaml 
        
   "path2qb_libs" & "path2qb_dll" are found below the "qblade_configuration" object.

## Using the cost model 

The cost model is configured in `modeling_options.yaml`, setting the following parameters:
   ```yaml
   OPEX:
        flag: True
   
   FCR:
        flag: True
        debt_fraction: 0.7
        tax_rate: 0.278
   
   Floris:
        flag: True
        floris_wind_data_file: ../../weis/wakelossfact/wind_data.txt
        floris_config_file: ../../weis/wakelossfact/emgauss_floating_model.yaml
        override_layout: True    # use a rectangular layout
        turbine_per_row: 7
   ```     
* **OPEX** and **FCR** are enabled by default. The calculated values replace `opex_per_kW` and `fixed_charge_rate` from the turbine file in the final LCOE calculation. Set the flags to `False` to use your own values.
* **Floris** is disabled by default. When disabled, the `wake_loss_factor` from the turbine file is used.
* The wind data file must be tab-separated, with a units row below the header and at least the columns `Vel` (wind speed, m/s) and `dir` (wind direction, deg).
* Relative file paths refer to the folder from which the script is run.

All options and default values are listed in `weis/inputs/modeling_schema.yaml`.

For additional information about the model features, please refer to the following reports, soon available [here](https://floatfarm-project.eu/deliverables/):
- FLOATFARM D6.1 - "Cost models and LCOE estimation for advanced floating offshore wind turbine technologies".
- FLOATFARM D6.2 - "Cost models and LCOE estimation for advanced floating offshore wind turbine array technologies".

## Troubleshooting

If you are having trouble creating the virtual environment try allocating more RAM to the WSL2 (e.g. https://learn.microsoft.com/en-us/answers/questions/1296124/how-to-increase-memory-and-cpu-limits-for-wsl2-win)

Verify that the correct package versions are installed (with the environment active):

        conda list openfast   # openfast and openfast_io should both be 4.0.2
        conda list wisdem     # wisdem should be 3.19.0
        conda list openraft   # openraft should be 1.3.2

The reference versions of the other packages are listed in [weis_dependencies.md](weis_dependencies.md) (WEIS) and [wisdem_raft_dependencies_and_changes.md](wisdem_raft_dependencies_and_changes.md) (WISDEM).
If a version does not match, reinstall only the affected package:

        conda install -c conda-forge openfast==4.0.2
        pip install openfast_io==4.0.2
        conda install -c conda-forge wisdem==3.19.0
        conda install -c conda-forge openraft==1.3.2

**NOTE:** Reinstalling WISDEM or RAFT overwrites the modified files. The changes described in `wisdem_raft_dependencies_and_changes.md` for the reinstalled package must then be applied again.

## Funding and Acknowledgements

The development of QBtoWEIS-CM2, including the adaptations and extensions of the original QBtoWEIS framework for the cost assessment of floating offshore wind systems, was
carried out within the framework of the [FLOATFARM](https://floatfarm-project.eu/) project.

FLOATFARM (Developing the Next Generation of Environmentally-Friendly Floating Wind Farms with Innovative Technologies and Sustainable Solutions) has received funding from the European Union's Horizon Europe research and innovation programme under [Grant Agreement No. 101136091](https://cordis.europa.eu/project/id/101136091).

**Funded by the European Union.**

## License

QBtoWEIS-CM2 is distributed under the Apache License, Version 2.0.

The original QBtoWEIS framework is also distributed under the Apache License, Version 2.0.

The original software and the modifications introduced in this fork are subject to their respective copyright notices.

See the [LICENSE](LICENSE) file for details.

Third-party software and dependencies remain subject to their respective licenses.

## Citation

If you use QBtoWEIS-CM2 in your research, please cite the corresponding software release using the citation metadata provided in [CITATION.cff](CITATION.cff).

We also encourage users to cite the original QBtoWEIS framework and the underlying software tools used in their analyses.

