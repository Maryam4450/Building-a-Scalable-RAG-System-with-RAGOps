# Replica scaling test: 1, 2 and 4 replicas of embedding + retrieval at 1/10/25/50/100 users (LLM not called).
# Run from the project root. Takes about 20-25 minutes. Results go to loadtest/results/scale/.
New-Item -ItemType Directory -Force loadtest\results\scale | Out-Null
foreach ($r in 1,2,4) {
  docker compose up -d --wait --scale embedding=$r --scale retrieval=$r embedding retrieval
  Start-Sleep -Seconds 20
  foreach ($u in 1,10,25,50,100) {
    Write-Host "=== replicas=$r users=$u ==="
    $name = "loadtest/results/scale/r${r}_u${u}"
    $p = Start-Process uv -ArgumentList "run locust -f loadtest/locustfile_nollm.py --host http://localhost:8080 --headless --only-summary -u $u -r 10 -t 60s --csv $name" -NoNewWindow -PassThru
    Start-Sleep -Seconds 40
    docker stats --no-stream --format "{{.Name}},{{.CPUPerc}},{{.MemUsage}}" | Set-Content "${name}_resources.csv"
    $p.WaitForExit()
    Start-Sleep -Seconds 10
  }
}
docker compose up -d --wait --scale embedding=2 --scale retrieval=2 embedding retrieval
