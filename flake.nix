{
  description = "Mica-v0.5-4B decision extension for Gufo";
  # Requires Gufo API >= 0.3.156 (pr/decision-api-errors-cancel) and the
  # gufo::qwen_hip export seam (pr/qwen-hip-export). Update this pin once both
  # PRs land on gufo-org/gufo main.
  inputs.gufo.url = "github:gufo-org/gufo/d6bdff671a2faa7a7128ac55f5723087ffe3ac3e";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self ];
    };
  };
}
