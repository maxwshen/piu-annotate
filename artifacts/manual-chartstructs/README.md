Contains chartstruct csvs manually updated with limb annotations from manual jsons.

On 9/21/24, I updated chart struct CSV to include metadata, which is used in 
featurizing. This makes previous chart struct CSVs incompatible

piucenter-manual-090624 are old chartstructs (outdated parsing) that are updated
with manually annotated jsons. They are useful as training data, but not for
final visualization because parsing is outdated.

piucenter-manual-090624 is made with:
```shell
python update_folder_chartstruct_with_json.py --chart_json_folder /home/maxwshen/piu-annotate/artifacts/manual-jsons/piucenter-070824-v1/ --chart_struct_csv_folder /home/maxwshen/piu-annotate/artifacts/chartstructs/piucenter-dijkstra-090124/ --output_folder /home/maxwshen/piu-annotate/artifacts/manual-chartstructs/piucenter-manual-090624
```