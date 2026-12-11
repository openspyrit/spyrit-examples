# Practical Session: Single-Pixel Hyperspectral Imaging with ONE-PIX

We provide here the code for the practical session that is part of the 'Image reconstruction' module (INSA Lyon, see the [course page](https://www.creatis.insa-lyon.fr/~ducros/WebPage/teaching.html)).

* The lecture handouts can be downloaded [here](https://www.creatis.insa-lyon.fr/~ducros/AR/lectures.pdf) (2026).
* The handout of the practical session is provided at the beginning of the session.

The practical session is based on the [ONE-PIX](https://www.photonics-open-projects.com/one-pix/) educational toolkit for hyperspectral imaging. ONE-PIX acquires a hypercube with a single-point spectrometer and a video projector: the scene is illuminated by a sequence of Hadamard patterns, and the spectrometer measures the total reflected spectrum for each pattern. The image is then reconstructed for each wavelength.

Students are invited to fill in the blanks of `main_student.py` (lines marked `TODO`), following the questions of the practical session handout. The script implements three reconstruction methods:
* least squares;
* Tikhonov regularization;
* total variation (TV) regularization.

*Authors:* N Ducros

*Contact:* nicolas.ducros@insa-lyon.fr, CREATIS Laboratory, INSA Lyon, France.



# Install the dependencies

We recommend using a virtual (e.g., conda) environment.
```shell
conda create --name onepix
conda activate onepix
```

The script relies on the [SPyRiT](https://github.com/openspyrit/spyrit) package, which can be installed via `pip`. It was tested with SPyRiT 3.1.1.
```shell
conda install pip
pip install spyrit
pip install matplotlib
```


# Get the script and data

1. Get the source code from GitHub
    ```shell
    git clone https://github.com/openspyrit/spyrit-examples.git
    cd spyrit-examples/2026_onepix/
    ```

2. Use the raw measurements acquired with ONE-PIX during the session, or download an example acquisition from the [tomoradio warehouse](https://tomoradio-warehouse.creatis.insa-lyon.fr/#folder/6a1087225363131190d01863). Place the acquisition folder in `data/`. The directory structure should be

        |---spyrit-examples
        |   |---2026_onepix
        |   |   |---data
        |   |   |   |---ONE-PIX_raw_acquisition_23_11_2026_17-02-53
        |   |   |   |   |---spectra_23_11_2026_17-02-53.npy
        |   |   |   |   |---patterns_order_23_11_2026_17-02-53.npy
        |   |   |---main_student.py

    To use another acquisition, change the variable `suffix` at the top of `main_student.py`.


# Run the script

```shell
python main_student.py
```

The script runs before any line is completed, but the reconstructed images remain blank until the corresponding `TODO` lines are filled in.
