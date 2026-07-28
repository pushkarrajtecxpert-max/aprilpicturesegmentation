name: Docker

on:
  push:
    branches: [main]

jobs:
  docker:

    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - name: Build Image
        run: |
          docker build -t yolo-fastapi .
