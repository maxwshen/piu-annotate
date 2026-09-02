# piu-annotate

Python code for annotating Pump It Up stepcharts with predicted foot use, skills, and more. 
The main input are `.ssc` stepchart simfiles (we use rayden-61's).
The main output are `.json` files with foot use annotations, which notes occur at which times, and metadata like annotated skills, chart name, difficulty, etc. These `.json` files are the data used for front-end visualization on www.piucenter.com. The code for the web app is at https://github.com/maxwshen/piu-vis-ss.

In principle, the annotation code provided here can be used for any Pump It Up simfiles, including for  custom stepcharts. While I do not have specific plans to support Phoenix 2 as of May 2026, the code here could be used by anyone on Phoenix 2 simfiles.

## Setup
```bash
conda env create -f environment.yml
conda activate piu-annotate
```

Verify the CUDA PyTorch installation:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
```

## Preparing input files

Clone rayden's simfiles.
```bash
git clone https://github.com/rayden-61/PIU-Simfiles.git
```

Obtain a json of phoenix-accessible stepcharts. Get or make API token here: https://piuscores.arroweclip.se/Account. Use API token to request here: https://piuscores.arroweclip.se/swagger/index.html. GET: /api/charts. Use count=20000 or some large value. This json is used to filter custom stepcharts from rayden's simfiles, down to those present in Phoenix.
We place this in `artifacts/accessible-stepcharts/050726-arroweclipse.json`. 

## Processing

Convert .ssc to chartstructs, an internal data format representing note information.
```bash
python -m cli.ingest.make_chartstructs --charts_list_json artifacts/accessible-stepcharts/050726-arroweclipse.json --simfiles_folder PIU-Simfiles-rayden-61-030925/ --output_chartstruct_folder artifacts/chartstructs/050726/
```

Run limb predictions, skipping existing ones
```bash
python -m cli.limbuse.predict_limbs --config artifacts/models/120524/model-config.yaml --chart_struct_csv_folder artifacts/chartstructs/050726/ --singles_or_doubles singles

python -m cli.limbuse.predict_limbs --config artifacts/models/120524/model-config.yaml --chart_struct_csv_folder artifacts/chartstructs/050726/ --singles_or_doubles doubles
```

Update chart metadata
```bash
# this script depends on limb predictions, to adjust eNPS for staggered brackets.
python -m cli.display_metadata.update_chartstruct_holdticks_metadata --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/ --rerun_all True

# annotate metadata for eNPS timeline visualization
python -m cli.display_metadata.enps_timeline --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/
```

Segment charts
```bash
python -m cli.segment.segment_charts --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/
```

Rebuild segment feature store: used for section difficulty prediction, similar sections, tier lists, etc.
```bash
# update segment featurization
# we need to update feature-store-segment.pkl -- it's used to find similar sections
# this command *does not* retrain models
python -m cli.difficulty.train_segment_difficulty --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/ --rerun_ftstore_segment True --rerun_ftstore_stepchart True

python -m cli.difficulty.annotate_segment_difficulty_with_segment_model --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/
```

Annotate similar charts, similar sections
```bash
# depends on skills, enps timeline data only
python -m cli.page_content.skills_page --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/ --rerun True

# depends on skills_page's df
python -m cli.display_metadata.similar_charts --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/

# depends on segmentation, ftstore_segment
python -m cli.display_metadata.similar_segments --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/

python -m cli.display_metadata.segment_skills --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/
```

Create page content for piucenter
```bash
# depends on ft-store-stepchart
python -m cli.page_content.tierlists --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/

# depends on skill_page's df, enps timeline data
python -m cli.page_content.chart_table --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/
```

Create chartstruct jsons for piucenter visualization
```bash
python -m cli.chartjson.convert_chartstructs_to_json --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/
```

Make a simple search json, showing which charts have manual annotations
```bash
python -m cli.chartjson.make_search_json --chart_json_folder artifacts/chartstructs/050726/lgbm-120524/chart-json/
```

Copy chart jsons to front-end web app repo for visualization
```bash
mkdir /home/piu-vis-ss/public/chart-jsons/050726/

cp -r artifacts/chartstructs/050726/lgbm-120524/chart-json/* /home/piu-vis-ss/public/chart-jsons/050726/

mkdir /home/piu-vis-ss/public/chart-jsons/050726/
cp artifacts/chartstructs/050726/lgbm-120524/page-content/* /home/piu-vis-ss/public/chart-jsons/050726/
```

## Fixing annotation issues
1. Check hands: Highlights lines in charts where hands are annotated. Usually this indicates an annotation error, as most charts do not use hands.

```bash
python -m debug.check_hands --chart_struct_csv_folder artifacts/chartstructs/050726/lgbm-120524/
```

2. Import manual jsons. Manual jsons can be created through the front-end web app to fix annotation issues. The code here converts manual jsons to chartstructs.  

```bash
python -m ingest.update_folder_chartstruct_with_json --chart_struct_csv_folder artifacts/chartstructs/050726/ --chart_json_folder artifacts/manual-jsons/manual-annot-122824 --output_folder artifacts/manual-chartstructs/122824/
```

```bash
python -m ingest.match_cs_to_json --chart_struct_csv_folder artifacts/chartstructs/050726/ --manual_json_folder artifacts/manual-jsons/
```

3. Rerun predictions. Charts with manual annotations skip ML predictions, and just have their input copied to the output. 

```bash
python -m limbuse.predict_limbs --config /home/maxwshen/piu-annotate/artifacts/models/120524/model-config.yaml --chart_struct_csv_folder artifacts/chartstructs/050726/ --rerun_manual True

python -m limbuse.predict_limbs --config /home/maxwshen/piu-annotate/artifacts/models/120524/model-config.yaml --chart_struct_csv_folder artifacts/chartstructs/050726/ --rerun_manual True --singles_or_doubles doubles
```
