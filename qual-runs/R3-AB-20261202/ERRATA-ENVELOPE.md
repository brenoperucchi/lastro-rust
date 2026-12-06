# Errata antes de qualquer dado: envelope do serviço (04/12/2026)

O item 3.9 do `CRITERIO.md` cita o `janela-gpu-basalt.sh` (cópia do `janela-gpu-strata.sh` com `UNIDADE=basalt.service`). Em 04/12, antes de qualquer pedido do A/B, a GPU estava com outro preset: `basalt-huihui.service` (porta 18288, `Conflicts=basalt.service strata.service`), e o `basalt.service` estava `inactive`. Com o envelope antigo a janela não liberaria a placa (o roteiro recusaria por GPU ocupada).

A janela usa então `janela-gpu-basalt-huihui.sh`: a mesma cópia do `janela-gpu-strata.sh`, só com `UNIDADE=basalt-huihui.service` (diff conferido: muda só a linha 15 e o comentário da 24), portanto os mesmos códigos de saída. Nada da medida, do roteiro, do analisador ou da decisão muda; o critério congelado (`CRITERIO-ANTES-DE-DADOS.sha256`) continua valendo. O serviço religado é o mesmo preset que estava no ar (`basalt-huihui.service`).

## Atualização das 15h37 (04/12, ainda antes de qualquer dado)

O Debian passou a ter duas RTX 5090. A GPU 0 (`GPU-3a906154-4c77-535e-a794-36717dda1e8f`, a mesma `LASTRO_GPU_UUID` do `g5.env`) está com `basalt-qwen4.service` (Qwen4). A GPU 1 (`GPU-49f1aa29-caa9-efc2-5578-2916deb9cbff`) está com `jev.service` (OpenJev Q8_0, porta 18290), ligado às 15h33. O `basalt-huihui.service` não está mais no ar.

A janela passa a usar `janela-gpu-basalt-qwen4.sh`, copiado do `janela-gpu-basalt-huihui.sh` com duas mudanças:
- `UNIDADE=basalt-qwen4.service`;
- `GPU_ALVO=<UUID da GPU 0>`, com `-i "$GPU_ALVO"` nas duas consultas do `gpu_estado`, linhas 125 e 126.

O envelope antigo consultava todas as placas. Com o `jev.service` fixo na GPU 1, ele nunca veria a GPU vazia. O roteiro já mede só na `LASTRO_GPU_UUID`, e os códigos de saída são os mesmos. O `jev.service` continua rodando na GPU 1 durante a janela, a menos que o Breno decida pará-lo.
