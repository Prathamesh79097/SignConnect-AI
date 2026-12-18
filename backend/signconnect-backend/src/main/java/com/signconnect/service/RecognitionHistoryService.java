
package com.signconnect.service;

import java.util.List;

import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;

import com.signconnect.dto.RecognitionHistoryRequest;
import com.signconnect.dto.RecognitionHistoryResponse;
import com.signconnect.entity.RecognitionHistory;
import com.signconnect.entity.User;
import com.signconnect.repository.ConversationRepository;
import com.signconnect.repository.RecognitionHistoryRepository;
import com.signconnect.repository.UserRepository;

import jakarta.persistence.EntityManager;

@Service
public class RecognitionHistoryService {

    private final RecognitionHistoryRepository recognitionHistoryRepository;
    private final ConversationRepository conversationRepository;
    private final UserRepository userRepository;
    private final EntityManager entityManager;

    public RecognitionHistoryService(
            RecognitionHistoryRepository recognitionHistoryRepository,
            ConversationRepository conversationRepository,
            UserRepository userRepository,
            EntityManager entityManager) {

        this.recognitionHistoryRepository = recognitionHistoryRepository;
        this.conversationRepository = conversationRepository;
        this.userRepository = userRepository;
        this.entityManager = entityManager;
    }

    private User getAuthenticatedUser(String email) {
        return userRepository.findByEmail(email)
                .orElseThrow(() -> new ResponseStatusException(
                        HttpStatus.UNAUTHORIZED,
                        "Authenticated user not found"
                ));
    }

    @Transactional
    public RecognitionHistoryResponse saveRecognition(
            String email,
            RecognitionHistoryRequest request) {

        User user = getAuthenticatedUser(email);

        if (request.conversationId() != null) {
            conversationRepository
                    .findByConversationIdAndUserId(
                            request.conversationId(),
                            user.getUserId()
                    )
                    .orElseThrow(() -> new ResponseStatusException(
                            HttpStatus.NOT_FOUND,
                            "Conversation not found"
                    ));
        }

        RecognitionHistory history = new RecognitionHistory();

        history.setUserId(user.getUserId());
        history.setConversationId(request.conversationId());
        history.setRecognizedText(request.recognizedText());
        history.setRecognitionType(request.recognitionType());
        history.setConfidenceScore(request.confidenceScore());
        history.setDetectedLanguage(request.detectedLanguage());
        history.setModelName(request.modelName());

        RecognitionHistory savedHistory =
                recognitionHistoryRepository.saveAndFlush(history);

        entityManager.refresh(savedHistory);

        return mapToResponse(savedHistory);
    }

    @Transactional(readOnly = true)
    public List<RecognitionHistoryResponse> getMyRecognitionHistory(
            String email) {

        User user = getAuthenticatedUser(email);

        return recognitionHistoryRepository
                .findAllByUserIdOrderByCreatedAtDesc(user.getUserId())
                .stream()
                .map(this::mapToResponse)
                .toList();
    }

    @Transactional(readOnly = true)
    public RecognitionHistoryResponse getRecognitionById(
            String email,
            Long recognitionId) {

        User user = getAuthenticatedUser(email);

        RecognitionHistory history =
                recognitionHistoryRepository
                        .findByRecognitionIdAndUserId(
                                recognitionId,
                                user.getUserId()
                        )
                        .orElseThrow(() -> new ResponseStatusException(
                                HttpStatus.NOT_FOUND,
                                "Recognition history not found"
                        ));

        return mapToResponse(history);
    }

    @Transactional(readOnly = true)
    public List<RecognitionHistoryResponse> getConversationHistory(
            String email,
            Long conversationId) {

        User user = getAuthenticatedUser(email);

        conversationRepository
                .findByConversationIdAndUserId(
                        conversationId,
                        user.getUserId()
                )
                .orElseThrow(() -> new ResponseStatusException(
                        HttpStatus.NOT_FOUND,
                        "Conversation not found"
                ));

        return recognitionHistoryRepository
                .findAllByConversationIdAndUserIdOrderByCreatedAtDesc(
                        conversationId,
                        user.getUserId()
                )
                .stream()
                .map(this::mapToResponse)
                .toList();
    }

    private RecognitionHistoryResponse mapToResponse(
            RecognitionHistory history) {

        return new RecognitionHistoryResponse(
                history.getRecognitionId(),
                history.getConversationId(),
                history.getRecognizedText(),
                history.getRecognitionType(),
                history.getConfidenceScore(),
                history.getDetectedLanguage(),
                history.getModelName(),
                history.getCreatedAt()
        );
    }
}
