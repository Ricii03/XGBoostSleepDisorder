# Setup Environment untuk Sleep Quality Prediction

## Opsi 1: Menggunakan Conda (Recommended)

```bash
# Buat environment dari environment.yml
conda env create -f environment.yml

# Aktifkan environment
conda activate sleep-quality-env

# Install kernel untuk Jupyter
python -m ipykernel install --user --name sleep-quality-env --display-name "Sleep Quality Env"
```

## Opsi 2: Menggunakan Virtual Environment (venv)

```bash
# Buat virtual environment
python -m venv sleep-quality-env

# Aktifkan environment
# Windows:
sleep-quality-env\Scripts\activate
# Linux/Mac:
source sleep-quality-env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install Jupyter
pip install jupyter notebook ipykernel

# Install kernel untuk Jupyter
python -m ipykernel install --user --name sleep-quality-env --display-name "Sleep Quality Env"
```

## Menjalankan Notebook

```bash
# Pastikan environment sudah aktif, lalu:
jupyter notebook sleep_quality_preprocessing.ipynb
```

atau

```bash
jupyter lab sleep_quality_preprocessing.ipynb
```

## Catatan

- Pastikan Python 3.8+ terinstall
- Dataset harus berada di folder `Dataset/Sleep_health_and_lifestyle_dataset.csv`
- Folder `models/` dan `processed_data/` akan dibuat otomatis saat menjalankan notebook

