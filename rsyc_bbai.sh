#!/bin/bash
rsync -az --mkpath ./dataset/ beagle:/home/debian/tidl/dataset/
rsync -az --mkpath ./models/ beagle:/home/debian/tidl/models/
rsync -az --mkpath ./osrt-model-tools/ beagle:/home/debian/tidl/osrt-model-tools/
rsync -az --mkpath ./runtimes/ beagle:/home/debian/tidl/runtimes/
rsync -az --mkpath ./scripts/ beagle:/home/debian/tidl/scripts/
