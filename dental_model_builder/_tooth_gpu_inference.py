"""Run GPU inference without a Windows data-loader subprocess."""

from functools import lru_cache
import json
import sys
from types import SimpleNamespace

from torch.utils.data import DataLoader

from _tooth_inference import dental_model_seg, render_same_view, saxi_nets_lightning, torch


def single_scan_loader(*args, **kwargs):
    kwargs.update(num_workers=0, persistent_workers=False)
    return DataLoader(*args, **kwargs)


def serve():
    # ShapeAXI's per-scan prediction, label cleanup and output stay the same.
    # Only the model constructor is reused across requests in this process.
    load_model = saxi_nets_lightning.DentalModelSeg

    @lru_cache(maxsize=1)
    def shared_model(*, custom_model, device):
        return load_model(custom_model=custom_model, device=device)

    # Replace the constructor reference only in the entry-point module.
    # The model's own module must retain the class for its explicit super().
    dental_model_seg.saxi_nets_lightning = SimpleNamespace(DentalModelSeg=shared_model)
    parser = dental_model_seg.get_argparse()
    for line in sys.stdin:
        try:
            args = parser.parse_args(json.loads(line))
            dental_model_seg.main(args)
        except (Exception, SystemExit) as error:
            response = {"error": f"{type(error).__name__}: {error}"}
        else:
            response = {"ok": True}
        print("DENTAL_RESULT " + json.dumps(response), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(6)
    dental_model_seg.DataLoader = single_scan_loader
    saxi_nets_lightning.DentalModelSeg.render = render_same_view
    if sys.argv[1:] == ["--serve"]:
        serve()
    else:
        dental_model_seg.cml()
