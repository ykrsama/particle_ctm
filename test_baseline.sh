#cp runs/particle-ctm-submit-baseline0.1/best.pt runs/particle-ctm-submit-baseline0.1/best_backup.pt
#python eval/test.py --config runs/particle-ctm-submit-baseline0.1/config.yaml --checkpoint runs/particle-ctm-submit-baseline0.1/best_backup.pt --max-batches 8
cp runs/particle-ctm-submit-baseline0.2/best.pt runs/particle-ctm-submit-baseline0.2/best_backup.pt
python eval/test_particle_synapse.py --config runs/particle-ctm-submit-baseline0.2/config.yaml --checkpoint runs/particle-ctm-submit-baseline0.2/best_backup.pt --max-batches 2
