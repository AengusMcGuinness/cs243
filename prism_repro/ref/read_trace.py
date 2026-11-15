"""Load Prism's real_trace.pkl with an unpickler that only allows trace.Request; dump JSON."""
import json, pickle, sys
class Request:
    def __setstate__(self, s): self.__dict__.update(s)
class Safe(pickle.Unpickler):
    def find_class(self, mod, name):
        if (mod, name) == ("trace", "Request"): return Request
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")
obj = Safe(open(sys.argv[1], "rb")).load()
adapters, reqs = obj[0], obj[1]
out = [{"t": r.req_time, "rank": int(r.adapter_dir.split("-")[-1]), "input_len": r.prompt_len,
        "output_len": r.output_len} for r in reqs]
json.dump({"adapters": [str(a) for a in adapters], "requests": out}, open(sys.argv[2], "w"))
print(type(obj), len(adapters), len(out), "keys", list(vars(reqs[0]).keys()))
